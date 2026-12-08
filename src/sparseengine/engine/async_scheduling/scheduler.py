"""CPU scheduling ahead of device completion, with ordered result retirement."""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence as ReadOnlySequence
from dataclasses import dataclass

import time

from sparseengine.utils.profiler import cpu_timing
from sparseengine.engine.async_scheduling.execution import AsyncDrainRequired
from sparseengine.engine.sequence import Sequence, SequenceStatus
from sparseengine.sampling_params import resolve_eos_token_ids
from sparseengine.utils.profiler import profiler


class _TokenHistoryView(ReadOnlySequence):
    """Bounded view of append-only history; snapshot cost is context independent."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.length = len(tokens)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, stride = index.indices(self.length)
            if stride == 1:
                return self.tokens[start:stop]
            return [self.tokens[i] for i in range(start, stop, stride)]
        if index < 0:
            index += self.length
        if index < 0 or index >= self.length:
            raise IndexError(index)
        return self.tokens[index]


def execution_snapshot(seq: Sequence) -> Sequence:
    # copy.copy uses Sequence's compact IPC state and loses rank-0 history.
    result = object.__new__(Sequence)
    result.__dict__ = dict(seq.__dict__)
    result.num_tokens += seq.num_pending_outputs
    result.num_pending_outputs = 0
    result.token_ids = _TokenHistoryView(seq.token_ids)
    return result


def speculative_execution_snapshot(seq: Sequence) -> Sequence:
    result = object.__new__(Sequence)
    result.__dict__ = dict(seq.__dict__)
    result.num_pending_outputs = 0
    result.token_ids = _TokenHistoryView(seq.token_ids)
    return result


@dataclass
class PendingStep:
    ticket: int
    seqs: list[Sequence]
    snapshots: list[Sequence]
    is_prefill: bool
    publishes: list[bool]
    speculative: bool = False
    spec_width: int = 0


class AsyncScheduler:
    def __init__(self, engine):
        self.engine = engine
        self.pending = deque()
        self.retiring: set[int] = set()
        self.discarded: set[int] = set()
        self.next_ticket = 0
        self.last_speculative_inflight = 0
        controller = getattr(engine.model_runner, "sparse_controller", None)
        self.requires_committed_token_history = bool(
            getattr(controller, "requires_committed_token_history", False))

    def abort(self, seq_id):
        scheduler = self.engine.scheduler
        owns = scheduler.abort(seq_id)
        referenced = any(seq_id == s.seq_id for p in self.pending for s in p.seqs)
        if owns or referenced:
            self.discarded.add(seq_id)
            self.retiring.add(seq_id)
        self._drain_discarded()
        self._retire_ready()

    def _drain_discarded(self):
        while self.pending and all(s.seq_id in self.discarded for s in self.pending[0].seqs):
            pending = self.pending[0]
            method = "collect_speculative" if pending.speculative else "collect_async"
            self.engine.model_runner.call(method, pending.ticket, sorted(self.discarded))
            self.pending.popleft()
            for seq, publish in zip(pending.seqs, pending.publishes):
                if publish:
                    seq.num_pending_outputs -= 1

    def _retire_ready(self):
        referenced = {s.seq_id for p in self.pending for s in p.seqs}
        ready = self.retiring - referenced
        if ready:
            pending_releases = getattr(self.engine, "_pending_slot_releases", None)
            if pending_releases is None:
                pending_releases = set()
                self.engine._pending_slot_releases = pending_releases
            pending_releases.update(ready)
            self.engine.model_runner.call("retire_async", sorted(ready))
            pending_releases.difference_update(ready)
            self.retiring.difference_update(ready)
            self.discarded.difference_update(ready)

    @cpu_timing.timed
    def _submit(self):
        engine = self.engine
        scheduler = engine.scheduler
        if getattr(engine, "_pending_prefix_prune_ids", ()):
            return False
        if self.requires_committed_token_history and any(
            any(step.publishes) for step in self.pending
        ):
            return False
        # A request whose final output is in flight needs no further work.
        if not scheduler.waiting and not any(
            s.num_completion_tokens + s.num_pending_outputs < s.max_tokens
            for s in scheduler.decoding
        ):
            return False
        scheduler._async_inflight = len(self.pending)
        try:
            with profiler.record("async_schedule"):
                seqs, is_prefill, preempted = scheduler.schedule()
        except AsyncDrainRequired:
            return False
        finally:
            scheduler._async_inflight = 0
        engine._release_preempted_sequences(preempted)
        if not seqs:
            return False
        if any(s.is_recompute_replay for s in seqs):
            # Recompute consumes accepted historical tokens, not device feedback.
            # Return ownership to the ordinary scheduler after draining.
            if is_prefill:
                scheduler.waiting.extendleft(reversed(seqs))
            return False
        snapshots = [execution_snapshot(s) for s in seqs]
        publishes = [not is_prefill or s.is_last_chunk_prefill for s in snapshots]
        ticket = self.next_ticket
        self.next_ticket += 1
        try:
            engine.model_runner.call("submit_async", ticket, snapshots, is_prefill)
        except BaseException:
            # Keep partially allocated requests visible to cancellation after a
            # failed submission, including the first prefill chunk.
            if is_prefill:
                scheduler.waiting.extendleft(reversed(seqs))
            raise
        for seq, publish in zip(seqs, publishes):
            if publish:
                seq.num_pending_outputs = seq.num_pending_outputs + 1
            if is_prefill:
                seq.num_prefilled_tokens += seq.current_chunk_size
                if seq.num_prefilled_tokens < seq.num_prompt_tokens:
                    seq.status = SequenceStatus.WAITING
                    scheduler._prefill_wait_since.setdefault(seq.seq_id, time.monotonic())
                    scheduler.waiting.appendleft(seq)
                else:
                    scheduler.memory_oracle.complete_prefill_execution(seq)
                    seq.status = SequenceStatus.RUNNING
                    scheduler.decoding.append(seq)
        self.pending.append(PendingStep(ticket, seqs, snapshots, is_prefill, publishes))
        return True

    def _submit_speculative(self):
        engine = self.engine
        runner = engine.model_runner
        scheduler = engine.scheduler
        if len(self.pending) >= min(engine.config.async_max_inflight, 2):
            return False
        if getattr(engine, "_pending_prefix_prune_ids", ()):
            return False
        if self.pending:
            tail = self.pending[-1]
            seqs = list(tail.seqs)
            if (scheduler.waiting or len(scheduler.decoding) != len(seqs)
                    or any(s.seq_id in self.discarded or s.status != SequenceStatus.RUNNING
                           or s not in scheduler.decoding for s in seqs)):
                return False
            inflight_width = tail.spec_width
        else:
            scheduled = scheduler.schedule()
            seqs, is_prefill, preempted = scheduled
            self._sync_fallback_scheduled = scheduled
            if is_prefill or preempted or not seqs:
                return False
            inflight_width = 0
        proposer = runner.dflash_proposer
        width = proposer.num_speculative_tokens + 1
        if (len(seqs) > runner.speculative_controller.max_batch_size
                or any(seq.is_recompute_replay or seq.benchmark_forced_token_ids is not None
                       or not proposer.store.has_context(seq.seq_id) for seq in seqs)
                or not runner.runtime_state.can_submit_speculative_async(seqs, width, inflight_width=inflight_width)):
            return False
        ticket = self.next_ticket
        self.next_ticket += 1
        actual_width = runner.call("submit_speculative", ticket, seqs)
        if not actual_width:
            return False
        self.pending.append(PendingStep(
            ticket, list(seqs), [], False, [True] * len(seqs), speculative=True, spec_width=actual_width,
        ))
        for seq in seqs:
            seq.num_pending_outputs += 1
        return True

    def _step_speculative(self, *, drain=False):
        engine = self.engine
        runner = engine.model_runner
        scheduler = engine.scheduler
        self._sync_fallback_scheduled = None
        max_inflight = min(engine.config.async_max_inflight, 2)
        while not drain and len(self.pending) < max_inflight:
            if not self._submit_speculative():
                break
        self.last_speculative_inflight = len(self.pending)
        if not self.pending:
            scheduled = self._sync_fallback_scheduled
            self._sync_fallback_scheduled = None
            return engine._step_sync(scheduled=scheduled)

        pending = self.pending[0]
        outcomes = runner.call("collect_speculative", pending.ticket, sorted(self.discarded))
        self.pending.popleft()
        finished = []
        engine.last_step_prompt_cache_hits = []
        engine.last_step_token_outputs = []
        engine.last_step_logprob_outputs = []
        count = 0
        for seq, outcome in zip(pending.seqs, outcomes, strict=True):
            seq.num_pending_outputs -= 1
            if seq.seq_id in self.discarded:
                continue
            scheduler.postprocess_multi_token([seq], [outcome])
            tokens = outcome.emitted_tokens
            count += len(tokens)
            engine.last_step_token_outputs.append((seq.seq_id, tokens))
            engine.last_step_logprob_outputs.append((seq.seq_id, outcome.token_logprobs or [None] * len(tokens),
                                                     outcome.top_logprobs or [None] * len(tokens)))
            if seq.is_finished:
                self.retiring.add(seq.seq_id)
                self.discarded.add(seq.seq_id)
                finished.append((seq.seq_id, seq.completion_token_ids, seq.completion_token_logprobs,
                                 seq.completion_top_logprobs))
        self._drain_discarded()
        self._retire_ready()
        engine._throughput_logger.record_step(-count)
        modes = scheduler.prefill_execution_mode_counts()
        waiting, decoding = len(scheduler.waiting), len(scheduler.decoding)
        engine._throughput_logger.record_state(waiting + decoding, waiting, decoding,
                                              modes["chunked"], modes["full"], modes["raw_offload"], "decode")
        return finished, -count

    @cpu_timing.timed
    def step(self, *, drain=False):
        engine = self.engine
        if drain and not self.pending:
            raise RuntimeError("Cannot drain an empty async queue")
        if getattr(engine.config, "resolved_speculative_method", ""):
            return self._step_speculative(drain=drain)
        with profiler.record("step"):
            while not drain and len(self.pending) < engine.config.async_max_inflight:
                if not self._submit():
                    break
            if not self.pending:
                # Capacity/recompute boundaries use the established synchronous
                # recovery path, with no outstanding GPU storage references.
                return engine._step_sync()
            pending = self.pending[0]
            tokens, logs = engine.model_runner.call(
                "collect_async", pending.ticket, sorted(self.discarded)
            )
            self.pending.popleft()
            sampled, tops = logs if logs is not None else ([None]*len(tokens), [None]*len(tokens))
            engine.last_step_token_outputs = []
            engine.last_step_logprob_outputs = []
            engine.last_step_prompt_cache_hits = [
                (s.seq_id, s.prefix_cache_hit_len) for s in pending.snapshots
            ] if pending.is_prefill else []
            finished = []
            for seq, token, logprob, top, publish in zip(
                pending.seqs, tokens, sampled, tops, pending.publishes
            ):
                if publish:
                    seq.num_pending_outputs -= 1
                if not publish or seq.seq_id in self.discarded:
                    continue
                seq.append_token(token, logprob, top)
                engine.last_step_token_outputs.append((seq.seq_id, [token]))
                engine.last_step_logprob_outputs.append((seq.seq_id, [logprob], [top]))
                eos = resolve_eos_token_ids(seq.eos_token_ids, engine.scheduler.eos_token_ids)
                if (not seq.ignore_eos and token in eos) or seq.num_completion_tokens >= seq.max_tokens:
                    seq.status = SequenceStatus.FINISHED
                    if seq in engine.scheduler.decoding:
                        engine.scheduler.decoding.remove(seq)
                    self.discarded.add(seq.seq_id)
                    self.retiring.add(seq.seq_id)
                    finished.append((seq.seq_id, seq.completion_token_ids,
                                     seq.completion_token_logprobs, seq.completion_top_logprobs))
            self._drain_discarded()
            self._retire_ready()
            count = sum(s.current_chunk_size for s in pending.snapshots) if pending.is_prefill else -len(tokens)
            engine._throughput_logger.record_step(count)
            scheduler = engine.scheduler
            prefills, decodes = len(scheduler.waiting), len(scheduler.decoding)
            modes = scheduler.prefill_execution_mode_counts()
            batch = ("pf-" + scheduler.prefill_execution_mode_for_batch(pending.snapshots)
                     if pending.is_prefill else "decode")
            engine._throughput_logger.record_state(
                prefills + decodes, prefills, decodes,
                modes["chunked"], modes["full"], modes["raw_offload"], batch,
            )
            return finished, count
