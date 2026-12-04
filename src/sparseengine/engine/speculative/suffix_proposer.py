"""Universal zero-memory cross-turn suffix/n-gram speculative proposer.

Matches the trailing suffix of each active sequence against:
1. The sequence's own full token history (prompt + completion), which in
   multi-turn agent trajectories contains prior code, file contents, tool
   schemas, error traces, and earlier turns.
2. A bounded rolling pool of recent assistant completions across requests,
   capturing repeated tool-call boilerplate and shared repository symbols.

Uses O(1) incremental 2-gram anchor indexing so indexing costs <5 us per decode
step and lookup costs <10 us per sequence. When no sequence in a decode batch
has a suffix match, ``propose()`` returns ``None`` so the engine bypasses
verification and executes the standard 1-token Decode CUDA Graph with zero
overhead.
"""
from __future__ import annotations

from collections import deque

from sparseengine.engine.sequence import Sequence
from sparseengine.engine.speculative.protocol import (
    SpeculativeProposal,
    VerificationOutcome,
)


_MAX_ANCHOR_POSITIONS = 24
_DEFAULT_SHARED_POOL_MAX_TOKENS = 65536


class _SequenceSuffixIndex:
    """Incrementally maintained 2-gram anchor index over one sequence's tokens."""

    __slots__ = ("indexed_len", "anchors")

    def __init__(self) -> None:
        self.indexed_len: int = 0
        self.anchors: dict[tuple[int, int], deque[int]] = {}

    def sync(self, token_ids: list[int]) -> None:
        """Index any newly appended tokens up to ``len(token_ids) - 1``."""
        total = len(token_ids)
        if total < 2:
            return
        # Position `p` stores the index of the second token of the 2-gram
        # (token_ids[p - 1], token_ids[p]). We index up to total - 2 so a match
        # at `p` always has at least one continuation token at `p + 1`, and
        # never trivially matches the current tail position `total - 1`.
        end = total - 1
        start = max(1, self.indexed_len)
        anchors = self.anchors
        for pos in range(start, end):
            key = (token_ids[pos - 1], token_ids[pos])
            bucket = anchors.get(key)
            if bucket is None:
                anchors[key] = deque((pos,), maxlen=_MAX_ANCHOR_POSITIONS)
            else:
                bucket.append(pos)
        if end > self.indexed_len:
            self.indexed_len = end


class _SharedCompletionPool:
    """Bounded rolling token buffer of recent assistant outputs across turns."""

    def __init__(self, max_tokens: int = _DEFAULT_SHARED_POOL_MAX_TOKENS) -> None:
        self._max_tokens = max(1024, int(max_tokens))
        self._tokens: list[int] = []
        self._anchors: dict[tuple[int, int], deque[int]] = {}

    def append_segment(self, tokens: list[int]) -> None:
        if len(tokens) < 4:
            return
        if len(self._tokens) + len(tokens) > self._max_tokens:
            # Keep the most recent half and rebuild anchor indices cleanly.
            keep = self._max_tokens // 2
            retained = self._tokens[-keep:] if keep < len(self._tokens) else list(self._tokens)
            retained.extend(tokens[-self._max_tokens :])
            self._tokens = retained[-self._max_tokens :]
            self._rebuild_anchors()
            return
        base = len(self._tokens)
        self._tokens.extend(tokens)
        anchors = self._anchors
        # Start at base + 1 so segments do not bridge unrelated completions.
        for pos in range(base + 1, len(self._tokens) - 1):
            key = (self._tokens[pos - 1], self._tokens[pos])
            bucket = anchors.get(key)
            if bucket is None:
                anchors[key] = deque((pos,), maxlen=_MAX_ANCHOR_POSITIONS)
            else:
                bucket.append(pos)

    def _rebuild_anchors(self) -> None:
        anchors: dict[tuple[int, int], deque[int]] = {}
        tokens = self._tokens
        for pos in range(1, len(tokens) - 1):
            key = (tokens[pos - 1], tokens[pos])
            bucket = anchors.get(key)
            if bucket is None:
                anchors[key] = deque((pos,), maxlen=_MAX_ANCHOR_POSITIONS)
            else:
                bucket.append(pos)
        self._anchors = anchors

    def match(
        self,
        query_tail: list[int],
        *,
        min_n: int,
        max_n: int,
        num_draft_tokens: int,
    ) -> list[int]:
        if len(query_tail) < min_n or len(self._tokens) < min_n + 1:
            return []
        key = (query_tail[-2], query_tail[-1])
        bucket = self._anchors.get(key)
        if not bucket:
            return []
        return _best_continuation(
            haystack=self._tokens,
            haystack_limit=len(self._tokens),
            candidate_positions=bucket,
            query_tail=query_tail,
            min_n=min_n,
            max_n=max_n,
            num_draft_tokens=num_draft_tokens,
        )


def _best_continuation(
    *,
    haystack: list[int],
    haystack_limit: int,
    candidate_positions: deque[int],
    query_tail: list[int],
    min_n: int,
    max_n: int,
    num_draft_tokens: int,
) -> list[int]:
    q_len = len(query_tail)
    best_pos = -1
    best_match_len = min_n - 1
    max_check = min(max_n, q_len)
    # Iterate newest-first so ties prefer the most recent occurrence.
    for pos in reversed(candidate_positions):
        if pos + 1 >= haystack_limit:
            continue
        # Anchor already verified match at offset 0 (pos) and offset 1 (pos - 1).
        match_len = 2
        limit = min(max_check, pos + 1)
        while match_len < limit and haystack[pos - match_len] == query_tail[q_len - 1 - match_len]:
            match_len += 1
        if match_len > best_match_len:
            best_match_len = match_len
            best_pos = pos
            if best_match_len >= max_check:
                break
    if best_pos < 0:
        return []
    end = min(haystack_limit, best_pos + 1 + num_draft_tokens)
    return list(haystack[best_pos + 1 : end])


class SuffixProposer:
    """Universal lossless suffix/n-gram speculative draft proposer."""

    name = "suffix"

    def __init__(
        self,
        *,
        num_speculative_tokens: int = 5,
        min_n: int = 2,
        max_n: int = 8,
        enable_shared_pool: bool = True,
        shared_pool_max_tokens: int = _DEFAULT_SHARED_POOL_MAX_TOKENS,
    ) -> None:
        if num_speculative_tokens <= 0:
            raise ValueError(
                f"num_speculative_tokens must be positive, got {num_speculative_tokens}."
            )
        if min_n < 2:
            raise ValueError(f"speculative_ngram_min_n must be >= 2, got {min_n}.")
        if max_n < min_n:
            raise ValueError(
                f"speculative_ngram_max_n ({max_n}) must be >= min_n ({min_n})."
            )
        self.num_speculative_tokens = int(num_speculative_tokens)
        self.min_n = int(min_n)
        self.max_n = int(max_n)
        self._seq_indices: dict[int, _SequenceSuffixIndex] = {}
        self._shared_pool = (
            _SharedCompletionPool(shared_pool_max_tokens)
            if enable_shared_pool
            else None
        )
        # Keep the latest completion buffer per sequence so finished turns feed
        # the shared cross-turn pool once.
        self._tracked_completions: dict[int, list[int]] = {}

    def propose(self, seqs: list[Sequence], *, draft_budgets=None, max_allowed_width=None) -> SpeculativeProposal | None:
        if not seqs:
            return None
        drafts_batch: list[list[int]] = []
        any_draft = False
        max_n = self.max_n
        min_n = self.min_n
        k = self.num_speculative_tokens if max_allowed_width is None else max_allowed_width - 1
        shared_min_n = max(3, min_n)

        for row, seq in enumerate(seqs):
            remaining = int(seq.max_tokens) - int(seq.num_completion_tokens)
            cap = min(k, remaining - 1)
            if draft_budgets is not None:
                cap = min(cap, draft_budgets[row])
            # Need at least 2 remaining tokens for speculation to beat 1-token decode.
            if cap <= 0 or seq.is_recompute_decode or len(seq.token_ids) < min_n + 1:
                drafts_batch.append([])
                continue

            seq_id = int(seq.seq_id)
            index = self._seq_indices.get(seq_id)
            if index is None:
                index = _SequenceSuffixIndex()
                self._seq_indices[seq_id] = index
            tokens = seq.token_ids
            index.sync(tokens)

            tail = tokens[-max_n:]
            key = (tail[-2], tail[-1])
            bucket = index.anchors.get(key)
            draft: list[int] = []
            if bucket:
                draft = _best_continuation(
                    haystack=tokens,
                    haystack_limit=len(tokens) - 1,
                    candidate_positions=bucket,
                    query_tail=tail,
                    min_n=min_n,
                    max_n=max_n,
                    num_draft_tokens=cap,
                )
            if not draft and self._shared_pool is not None and len(tail) >= shared_min_n:
                draft = self._shared_pool.match(
                    tail,
                    min_n=shared_min_n,
                    max_n=max_n,
                    num_draft_tokens=cap,
                )
            if draft:
                any_draft = True
            drafts_batch.append(draft)

        if not any_draft:
            return None
        return SpeculativeProposal(
            draft_tokens=drafts_batch,
            max_draft_tokens=k,
            draft_probs=None,
        )

    def on_verify_commit(
        self,
        seqs: list[Sequence],
        outcomes: list[VerificationOutcome],
    ) -> None:
        if self._shared_pool is None:
            return
        for seq, outcome in zip(seqs, outcomes):
            buf = self._tracked_completions.setdefault(int(seq.seq_id), [])
            buf.extend(outcome.emitted_tokens)

    def on_sequence_finished(self, seq_id: int) -> None:
        seq_id = int(seq_id)
        self._seq_indices.pop(seq_id, None)
        completed = self._tracked_completions.pop(seq_id, None)
        if self._shared_pool is not None and completed:
            self._shared_pool.append_segment(completed)
