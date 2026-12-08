"""GPU rejection sampling for a batch of causal verification chains."""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.distributed as dist

from sparseengine.engine.speculative.protocol import DraftDistribution, VerificationOutcome
from sparseengine.kernels.triton.speculative.verify_penalties import apply_verify_penalties, populate_seen
from sparseengine.sampling_params import resolve_eos_token_ids, resolve_forced_completion_token


class VerifySamplingWorkspace:
    def __init__(self, capacity, vocab, device, seed=0):
        from sparseengine.engine.speculative.rng import RejectionNoise

        self.noise = RejectionNoise(seed, device)
        self.penalty_seen = torch.empty((2, capacity, vocab + 1), dtype=torch.bool, device=device)
        self.host_params = torch.empty((6, capacity), dtype=torch.float32, pin_memory=True, device="cpu")
        self.params = torch.empty_like(self.host_params, device=device)
        self.history_host = torch.empty((2, capacity, 2), dtype=torch.int64, pin_memory=True, device="cpu")
        self.history_meta = torch.empty_like(self.history_host, device=device)
        self.budget_host = torch.empty(capacity, dtype=torch.int32, pin_memory=True, device="cpu")
        self.eos_host = None
        self.capacity = capacity
        self.previous_emission = None
        self.staging_allocator = None

    def stage(self, buffer):
        return buffer if self.staging_allocator is None else self.staging_allocator.acquire_host_tensor(buffer)

    def prepare(self, seqs, vocab):
        batch = len(seqs)
        if batch > self.capacity:
            raise ValueError("Speculative batch exceeds the prepared sampling capacity.")
        staging = self.stage(self.host_params)
        host = staging.numpy()
        for row, seq in enumerate(seqs):
            greedy = seq.temperature <= 1e-10
            host[:, row] = (
                1.0 if greedy else seq.temperature,
                1 if greedy else min(seq.top_k, vocab) if seq.top_k > 0 else vocab,
                1.0 if greedy else seq.top_p, seq.presence_penalty, seq.repetition_penalty, greedy,
            )
        self.params.copy_(staging, non_blocking=True)
        return self.params[:, :batch].unbind(0)


@dataclass(frozen=True)
class SamplingFacts:
    greedy: tuple[bool, ...]
    all_greedy: bool
    any_top_k: bool
    any_top_p: bool
    any_penalties: bool
    any_logprobs: bool
    has_explicit_draft_probs: bool

    @classmethod
    def inspect(cls, seqs, vocab, draft_probs):
        greedy = tuple(float(seq.temperature) <= 1e-10 for seq in seqs)
        all_greedy = all(greedy)
        return cls(
            greedy=greedy,
            all_greedy=all_greedy,
            any_top_k=not all_greedy and any(
                is_greedy or 0 < seq.top_k < vocab for seq, is_greedy in zip(seqs, greedy, strict=True)
            ),
            any_top_p=any(seq.top_p < 1.0 and not g for seq, g in zip(seqs, greedy, strict=True)),
            any_penalties=any(
                seq.presence_penalty != 0.0 or seq.repetition_penalty != 1.0 for seq in seqs
            ),
            any_logprobs=any(seq.logprobs is not None for seq in seqs),
            has_explicit_draft_probs=isinstance(draft_probs, DraftDistribution) or (draft_probs is not None and any(q is not None for q in draft_probs)),
        )


def _apply_penalties(seqs, logits, drafts, workspace=None, params=None):
    batch, _, vocab = logits.shape
    device = logits.device
    # Extra sink column at index ``vocab`` absorbs out-of-range IDs without GPU->CPU sync.
    if workspace is None:
        workspace = VerifySamplingWorkspace(batch, vocab, device)
        params = workspace.prepare(seqs, vocab)
    seen = workspace.penalty_seen.view(-1)[:2 * batch * (vocab + 1)].view(2, batch, vocab + 1)
    seen.zero_()
    host = workspace.stage(workspace.history_host).view(-1)[:4 * batch].view(2, batch, 2)
    metadata = workspace.history_meta.view(-1)[:4 * batch].view_as(host)
    entries = host.numpy()
    for row, seq in enumerate(seqs):
        for kind, getter in enumerate((seq.presence_penalty_token_ids_tensor, seq.repetition_penalty_token_ids_tensor)):
            ids = getter(device=device, vocab_size=vocab)
            entries[kind, row] = (ids.data_ptr(), ids.numel()) if ids is not None else (0, 0)
    metadata.copy_(host, non_blocking=True)
    populate_seen(metadata, seen)
    if workspace.previous_emission is not None:
        tokens, counts = workspace.previous_emission
        col = torch.arange(tokens.size(1), device=device)
        ids = torch.where(col < counts[:, None], tokens, vocab).long()
        seen.scatter_(2, ids.unsqueeze(0).expand(2, -1, -1), True)
    presence, repetition = params[3:5]
    return apply_verify_penalties(logits, drafts, seen, presence, repetition)


def _target_distributions(seqs, logits, facts, params=None, tp_size=1):
    from flashinfer.sampling import softmax, top_k_renorm_probs, top_p_renorm_probs

    batch, width, vocab = logits.shape
    if params is None:
        workspace = VerifySamplingWorkspace(batch, vocab, logits.device)
        params = workspace.prepare(seqs, vocab)
    temps, ks, ps, _, _, greedy = params
    values = logits.flatten(0, 1).float()
    min_temp = min(
        (float(seq.temperature) for seq, greedy in zip(seqs, facts.greedy, strict=True) if not greedy),
        default=1.0,
    )
    # FlashInfer scales before subtracting the maximum.
    if min_temp < 1e-3:
        values = values - values.amax(-1, keepdim=True)
    probs = softmax(values.contiguous(), temps.repeat_interleave(width))
    if facts.any_top_k:
        # FlashInfer 0.6.18 top_k_renorm_probs exposes no deterministic keyword.
        limits = ks.int().repeat_interleave(width)
        probs = top_k_renorm_probs(probs, limits)
    if facts.any_top_p:
        limits = ps.repeat_interleave(width)
        probs = top_p_renorm_probs(probs, limits, is_deterministic=tp_size > 1)
    probs = probs.view(batch, width, vocab)
    if any(facts.greedy):
        greedy = greedy.bool()[:, None, None]
        target_ids = logits.argmax(-1, keepdim=True)
        probs.masked_fill_(greedy, 0.0)
        probs.scatter_(-1, target_ids, torch.where(greedy, 1.0, probs.gather(-1, target_ids)))
    return probs


def _sample_point_mass(target, anchors, drafts, lengths, generator, noise=None):
    from sgl_kernel import tree_speculative_sampling_target_only

    batch, width, _ = target.shape
    device = target.device
    rows = torch.arange(batch * width, dtype=torch.long, device=device).view(batch, width)
    child = torch.arange(1, width + 1, dtype=torch.long, device=device)
    next_token = torch.where(child <= lengths[:, None], child, -1)
    next_sibling = torch.full_like(rows, -1)
    candidates = torch.cat((anchors[:, None], drafts), dim=1)
    if noise is not None:
        uniforms = noise.uniforms(batch, width + 1)
    else:
        gen_device = device if generator is None else generator.device
        uniforms = torch.rand((batch, width + 1), device=gen_device, generator=generator).to(device)
    predicts = torch.zeros((batch * width,), dtype=torch.int32, device=device)
    accept_index = torch.empty((batch, width), dtype=torch.int32, device=device)
    accepted = torch.empty((batch,), dtype=torch.int32, device=device)
    tree_speculative_sampling_target_only(
        predicts=predicts, accept_index=accept_index, accept_token_num=accepted,
        candidates=candidates, retrive_index=rows, retrive_next_token=next_token,
        retrive_next_sibling=next_sibling, uniform_samples=uniforms[:, :width].contiguous(),
        uniform_samples_for_final_sampling=uniforms[:, width].contiguous(),
        target_probs=target, draft_probs=torch.zeros_like(target),
        threshold_single=1.0, threshold_acc=1.0, deterministic=True,
    )
    return predicts.view(batch, width), accepted


def _sample_explicit(target, drafts, lengths, draft_probs, generator, noise=None):
    from flashinfer.sampling import chain_speculative_sampling

    batch, width, vocab = target.shape
    device = target.device
    ids = drafts.to(torch.int32)
    # A dummy point-mass draw at a short row's terminal column has the target
    # marginal, whether accepted or replaced. Later columns are discarded.
    active = torch.arange(width - 1, device=device) < lengths[:, None]
    if isinstance(draft_probs, torch.Tensor):
        # Caller owns this scratch, including the expanded DFlash2 selector q.
        q = draft_probs
        q.masked_fill_(~active.unsqueeze(-1), 0)
        chosen = drafts.unsqueeze(-1)
        q.scatter_(-1, chosen, torch.where(active.unsqueeze(-1), q.gather(-1, chosen), 1.0))
    else:
        # The host proposal interface also accepts partial per-sequence oracle inputs.
        q = target.new_zeros((batch, width - 1, vocab))
        q.scatter_(-1, drafts.unsqueeze(-1), 1.0)
        for row, row_probs in enumerate(draft_probs):
            if row_probs is not None:
                size = row_probs.size(0)
                dest = q[row, :size]
                dest.copy_(torch.where(active[row, :size, None], row_probs.to(dest), dest))
    rng = {}
    if noise is not None:
        rng.update(seed=noise.counter * 0x632BE59BD9B4E019 + noise.key, offset=noise.counter)
    elif generator is not None:
        if generator.device.type == "cpu":
            rng["seed"] = int(torch.randint(2**63 - 1, (), generator=generator, device="cpu"))
            rng["offset"] = 0
        else:
            rng["generator"] = generator
    tokens, _, accepted = chain_speculative_sampling(q, ids, target, **rng)
    return tokens, torch.minimum(accepted, lengths)


def _clip_eos(seqs, tokens, lengths, default_eos_token_ids, workspace=None):
    eos_rows = [
        () if seq.ignore_eos else resolve_eos_token_ids(seq.eos_token_ids, default_eos_token_ids)
        for seq in seqs
    ]
    max_eos = max(map(len, eos_rows))
    if max_eos == 0:
        return lengths
    shape = (len(seqs), max_eos)
    allocator = workspace.staging_allocator if workspace is not None else None
    if allocator is not None:
        host = allocator.acquire_pinned_host(shape, torch.long)
    elif workspace is not None:
        if workspace.eos_host is None or workspace.eos_host.numel() < workspace.capacity * max_eos:
            workspace.eos_host = torch.empty(
                workspace.capacity * max_eos, dtype=torch.long, device="cpu", pin_memory=tokens.is_cuda,
            )
        host = workspace.eos_host[:len(seqs) * max_eos].view(shape)
    else:
        host = torch.empty(shape, dtype=torch.long, device="cpu")
    values = host.numpy()
    values.fill(-1)
    for row, ids in enumerate(eos_rows):
        values[row, :len(ids)] = tuple(ids)
    eos = host.to(tokens.device, non_blocking=host.is_pinned())
    positions = torch.arange(1, tokens.size(1) + 1, device=tokens.device, dtype=lengths.dtype)
    matches = (tokens[:, :, None] == eos[:, None, :]) & (eos[:, None, :] >= 0)
    end = torch.where(matches.any(-1), positions, tokens.size(1)).amin(-1)
    return torch.minimum(lengths, end)


def _publish_outcomes(seqs, logits, tokens, kept, accepted, proposed, facts, on_publish=None, tp_sync=None):
    batch, width, vocab = logits.shape
    if tokens is None:
        packed = torch.empty((batch, 3 + width), device=logits.device, dtype=torch.long)
    else:
        counts = torch.stack((kept, accepted, proposed), dim=1).long()
        packed = torch.cat((counts, tokens.long()), dim=1)
    if tp_sync is not None:
        tp_sync.broadcast_accept(packed)
        if tokens is None:
            # The recurrent commit requires contiguous int32 counts on each rank.
            kept = packed[:, 0].to(torch.int32)
            tokens = packed[:, 3:].contiguous()
    max_logprobs = 0
    if facts.any_logprobs:
        max_logprobs = min(max(int(seq.logprobs or 0) for seq in seqs), vocab)
        logp = torch.log_softmax(logits.float(), dim=-1)
        emitted_logp = logp.gather(-1, tokens.long().clamp(min=0, max=vocab - 1).unsqueeze(-1)).squeeze(-1)
        payload = [packed, emitted_logp.contiguous().view(torch.int32).long()]
        if max_logprobs:
            values, ids = torch.topk(logp, max_logprobs, dim=-1)
            payload.append(ids.flatten(1))
            payload.append(values.flatten(1).view(torch.int32).long())
        packed = torch.cat(payload, dim=1)
    if on_publish is not None:
        host, copied = on_publish(packed, kept, tokens)
        return PendingVerification(seqs, host, copied, width, max_logprobs, facts.any_logprobs, kept, tokens)
    return _unpack_outcomes(seqs, packed.cpu(), width, max_logprobs, facts.any_logprobs)


@dataclass
class PendingVerification:
    seqs: list
    host: torch.Tensor
    event: torch.cuda.Event
    width: int
    max_logprobs: int
    any_logprobs: bool
    kept: torch.Tensor
    tokens: torch.Tensor

    def outcomes(self):
        self.event.synchronize()
        return _unpack_outcomes(self.seqs, self.host, self.width, self.max_logprobs, self.any_logprobs)


def _unpack_outcomes(seqs, host, width, max_logprobs, any_logprobs):
    batch = len(seqs)
    rows = host[:, :3 + width].tolist()
    token_lps = top_ids = top_lps = None
    if any_logprobs:
        token_lps = host[:, 3 + width:3 + 2 * width].to(torch.int32).view(torch.float32).tolist()
        if max_logprobs:
            ids, values = host[:, 3 + 2 * width:].split(width * max_logprobs, dim=1)
            top_ids = ids.reshape(batch, width, max_logprobs).tolist()
            top_lps = values.to(torch.int32).view(torch.float32).reshape(batch, width, max_logprobs).tolist()
    outcomes = []
    for row, (seq, result) in enumerate(zip(seqs, rows, strict=True)):
        keep, accept, propose, *emitted = result
        logps = [] if not any_logprobs or seq.logprobs is None else token_lps[row][:keep]
        top = []
        if any_logprobs and seq.logprobs is not None:
            top = [None] * keep
            if seq.logprobs > 0:
                top = [
                    dict(zip(ids[:seq.logprobs], values[:seq.logprobs], strict=True))
                    for ids, values in zip(top_ids[row][:keep], top_lps[row][:keep], strict=True)
                ]
        outcomes.append(VerificationOutcome(emitted[:keep], accept, propose, keep, logps, top))
    return outcomes


def _sample_shard_topk(seqs, logits, anchors, drafts, lengths, facts, group, vocab, distribution, params, noise):
    from sparseengine.kernels.triton.speculative.dflash_sparse_verify import (
        merge_shard_topk, pack_shard_topk, sparse_chain_speculative_sampling,
    )
    from sparseengine.engine.speculative.sharded_verify import gather_shards

    ks = [1 if greedy else seq.top_k for seq, greedy in zip(seqs, facts.greedy, strict=True)]
    k = max(ks)
    packed = pack_shard_topk(logits.flatten(0, 1).float().contiguous(),
                             max_top_k=k, col_offset=group.rank * logits.size(-1))
    gathered = gather_shards(packed, group).flatten(0, 1)
    vals, ids = merge_shard_topk(gathered, world=group.size, softcap=0.0, max_top_k=k)
    candidates = torch.cat((anchors[:, None], drafts), dim=1)
    uniforms = noise.uniforms(*candidates.shape)
    q_ids = drafts.unsqueeze(-1)
    q_vals = torch.ones_like(q_ids, dtype=torch.float32)
    if distribution is not None:
        width = drafts.size(1)
        if distribution.ids is not None:
            q_ids = distribution.ids[:, :width]
            q_vals = distribution.values[:, :width]
        else:
            # Only q(draft) and q on the target support enter rejection sampling.
            local = distribution.values[:, :width].float()
            peak = local.amax(-1)
            group.all_reduce(peak, op=dist.ReduceOp.MAX)
            local = (local - peak.unsqueeze(-1)).div_(params[0][:, None, None]).exp_()
            denom = group.all_reduce(local.sum(-1))
            support = ids.view(*candidates.shape, -1)[:, :width].long()
            extra = torch.where((support == drafts.unsqueeze(-1)).any(-1), -1, drafts)
            q_ids = torch.cat((support, extra.unsqueeze(-1)), dim=-1)
            col = q_ids - group.rank * local.size(-1)
            values = local.gather(-1, col.clamp(0, local.size(-1) - 1))
            q_vals = group.all_reduce(values.masked_fill((col < 0) | (col >= local.size(-1)), 0))
            q_vals /= denom.unsqueeze(-1)
            q_vals = torch.where(params[5].bool()[:, None, None], (q_ids == drafts.unsqueeze(-1)).float(), q_vals)
    accepted, bonus = sparse_chain_speculative_sampling(
        sup_vals=vals, sup_ids=ids, candidates=candidates, lengths=lengths,
        q_ids=q_ids, q_vals=q_vals, temperatures=params[0],
        top_ks=params[1].to(torch.int32), max_top_k=k, vocab_size=vocab,
        uniform_samples=uniforms[:, :-1], uniform_samples_final=uniforms[:, -1].contiguous(),
    )
    tokens = torch.cat((drafts, bonus[:, None]), dim=1)
    tokens.scatter_(1, accepted.long()[:, None], bonus[:, None])
    return tokens, accepted


def verify_gpu_batch(
    seqs, logits, anchors, drafts, proposed, draft_probs, *, default_eos_token_ids, generator, tp_sync=None, workspace=None, on_publish=None,
):
    _, width, vocab = logits.shape
    device = logits.device
    group = tp_sync.group if tp_sync is not None else None
    parallel = group is not None and group.size > 1
    if parallel:
        vocab *= group.size
    noise = workspace.noise if workspace is not None and generator is None else None
    if workspace is None:
        workspace = VerifySamplingWorkspace(len(seqs), vocab, device)
    params = workspace.prepare(seqs, vocab)
    facts = SamplingFacts.inspect(seqs, vocab, draft_probs)
    budget_host = workspace.stage(workspace.budget_host)
    budget_host.numpy()[:len(seqs)] = [max(1, seq.max_tokens - seq.num_completion_tokens) for seq in seqs]
    budget = budget_host[:len(seqs)].to(device, non_blocking=budget_host.is_pinned())
    lengths = torch.minimum(proposed, budget - 1)
    positions = torch.arange(width - 1, dtype=torch.int32, device=device)
    valid = (drafts >= 0) & (drafts < vocab)
    if width > 1:
        first_invalid = torch.where(valid, width - 1, positions).amin(-1)
        lengths = torch.minimum(lengths, first_invalid)
    sharded = parallel and not facts.any_penalties and not facts.any_logprobs
    sparse_topk = (sharded and noise is not None and not facts.all_greedy and not facts.any_top_p
                   and (draft_probs is None or isinstance(draft_probs, DraftDistribution))
                   and all(g or 0 < s.top_k <= 64 for s, g in zip(seqs, facts.greedy, strict=True)))
    gathered = parallel and not (sharded and facts.all_greedy or sparse_topk)
    if gathered:
        shards = group.gather(logits.contiguous())
        if group.rank == 0:
            logits = torch.cat(shards, dim=-1)
        if not facts.all_greedy and isinstance(draft_probs, DraftDistribution) and draft_probs.ids is None:
            shards = group.gather(draft_probs.values[:, :width - 1].contiguous())
            if group.rank == 0:
                draft_probs = DraftDistribution(torch.cat(shards, dim=-1))
    if gathered and group.rank != 0:
        tokens = accepted = None
    elif sparse_topk:
        tokens, accepted = _sample_shard_topk(
            seqs, logits, anchors, drafts, lengths, facts, group, vocab, draft_probs, params, workspace.noise,
        )
    else:
        if facts.any_penalties:
            logits = _apply_penalties(seqs, logits, drafts, workspace, params)
        if facts.all_greedy:
            if sharded:
                from sparseengine.engine.speculative.sharded_verify import sharded_argmax
                tokens = sharded_argmax(logits, group.rank * logits.size(-1), group)
            else:
                tokens = logits.argmax(-1)
            accepted = lengths
            if width > 1:
                first_mismatch = torch.where(drafts == tokens[:, :-1], width - 1, positions).amin(-1)
                accepted = torch.minimum(accepted, first_mismatch)
        else:
            target = _target_distributions(seqs, logits, facts, params, group.size if parallel else 1)
            safe_drafts = drafts.clamp(0, vocab - 1)
            if facts.has_explicit_draft_probs and width > 1:
                if isinstance(draft_probs, DraftDistribution):
                    values = draft_probs.values[:, :width - 1].float()
                    if draft_probs.ids is None:
                        from flashinfer.sampling import softmax
                        q = softmax(values.flatten(0, 1).contiguous(), params[0].repeat_interleave(width - 1)).view_as(values)
                        q.masked_fill_(params[5].bool()[:, None, None], 0.)
                        selected = q.gather(-1, safe_drafts.unsqueeze(-1))
                        q.scatter_(-1, safe_drafts.unsqueeze(-1), torch.where(params[5].bool()[:, None, None], 1., selected))
                    else:
                        q = torch.zeros_like(target[:, :-1]).scatter_(-1, draft_probs.ids[:, :width - 1], values)
                    draft_probs = q
                tokens, accepted = _sample_explicit(target, safe_drafts, lengths, draft_probs, generator, noise)
            else:
                tokens, accepted = _sample_point_mass(target, anchors, safe_drafts, lengths, generator, noise)
    workspace.noise.counter.add_(1)
    if parallel and group.rank != 0:
        # Rank zero owns EOS clipping and optional logprobs. Other ranks consume
        # its complete decision before publishing or modifying recurrent state.
        return _publish_outcomes(
            seqs, logits, None, None, None, proposed, replace(facts, any_logprobs=False),
            on_publish, tp_sync,
        )
    forced = [(row, resolve_forced_completion_token(seq, vocab)) for row, seq in enumerate(seqs)
              if getattr(seq, "benchmark_forced_token_ids", None) is not None]
    if forced:
        rows, values = torch.tensor(forced, dtype=torch.long, device=device).unbind(1)
        tokens[rows, 0] = values.to(tokens.dtype)
        accepted[rows] = 0
    kept = _clip_eos(seqs, tokens, accepted + 1, default_eos_token_ids, workspace)
    accepted = torch.minimum(accepted, kept)
    return _publish_outcomes(
        seqs, logits, tokens.long(), kept, accepted, proposed, facts, on_publish,
        tp_sync if parallel else None,
    )


def warm_verify_sampling(workspace, model, lm_head, tp_sync, widths):
    """Exercise the production sampler before sealing the startup memory/compilation profile."""
    from sparseengine.engine.sequence import Sequence
    from sparseengine.sampling_params import SamplingParams

    device = workspace.params.device
    group = tp_sync.group
    sampled = Sequence([0], SamplingParams(temperature=.7, top_k=40, top_p=.9,
                                           presence_penalty=.5, max_tokens=max(widths) + 2))
    sampled.append_token(0)
    counter = workspace.noise.counter.clone()
    for width in widths:
        batch = workspace.capacity if width == max(widths) else 1
        logits = lm_head.weight.new_zeros((batch, width, lm_head.weight.size(0)))
        tokens = torch.zeros((batch, width - 1), dtype=torch.long, device=device)
        lengths = torch.full((batch,), width - 1, dtype=torch.int32, device=device)
        distribution = None
        if model.markov_head is not None:
            distribution = DraftDistribution(logits[:, :-1])
        elif model.candidate_selector is not None:
            k = model.candidate_selector.top_k
            ids = torch.arange(k, device=device).expand(batch, width - 1, k).contiguous()
            distribution = DraftDistribution(torch.full_like(ids, 1. / k, dtype=torch.float32), ids)
        def warm(seq):
            verify_gpu_batch([seq] * batch, logits, tokens[:, 0], tokens, lengths, distribution,
                             default_eos_token_ids=(), generator=None, workspace=workspace, tp_sync=tp_sync)
        warm(sampled)
        if group.size > 1:
            # These values cover each distinct local radix width / global support tile.
            for k in (1, 16, 17, 32, 33, 48, 49, 64):
                warm(Sequence([0], SamplingParams(temperature=.7, top_k=k, max_tokens=width + 2)))
    workspace.noise.counter.copy_(counter)
