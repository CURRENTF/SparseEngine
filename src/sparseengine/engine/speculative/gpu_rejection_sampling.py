"""GPU rejection sampling for a batch of causal verification chains."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from sparseengine.engine.speculative.protocol import VerificationOutcome
from sparseengine.sampling_params import resolve_eos_token_ids, resolve_forced_completion_token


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
            has_explicit_draft_probs=draft_probs is not None and any(q is not None for q in draft_probs),
        )


def _apply_penalties(seqs, logits, drafts):
    from sparseengine.kernels.triton.speculative.verify_penalties import apply_verify_penalties

    batch, _, vocab = logits.shape
    device = logits.device
    seen = torch.zeros((2, batch, vocab), dtype=torch.bool, device=device)
    history_ids = []
    for row, seq in enumerate(seqs):
        for kind, history in enumerate((seq._presence_penalty_tokens, seq._repetition_penalty_tokens)):
            if history is not None:
                offset = (kind * batch + row) * vocab
                history_ids.extend(offset + token for token in history.seen if 0 <= token < vocab)
    if history_ids:
        ids = torch.tensor(history_ids, dtype=torch.long, device=device)
        seen.view(-1).index_fill_(0, ids, True)
    presence = torch.tensor([seq.presence_penalty for seq in seqs], dtype=torch.float32, device=device)
    repetition = torch.tensor([seq.repetition_penalty for seq in seqs], dtype=torch.float32, device=device)
    return apply_verify_penalties(logits, drafts, seen, presence, repetition)


def _correct_filter_boundary(probs, scaled, ambiguous, ks, ps, width, greedy):
    """Restore the reference cutoff when a renormalizer retains a full tie group."""
    affected = ambiguous.cpu().tolist()
    by_k = {}
    for index, needs_correction in enumerate(affected):
        row = index // width
        if needs_correction and not greedy[row]:
            by_k.setdefault(ks[row], []).append(index)
    vocab = scaled.size(-1)
    for k, rows in by_k.items():
        indices = torch.tensor(rows, device=scaled.device)
        logits = scaled.index_select(0, indices)
        if k < vocab:
            top_values, top_ids = torch.topk(logits, k, dim=-1)
            values, order = top_values.sort(dim=-1, descending=True)
            ids = top_ids.gather(-1, order)
        else:
            values, ids = logits.sort(dim=-1, descending=True)
        filtered = torch.softmax(values, dim=-1)
        limits = torch.tensor([ps[i // width] for i in rows], dtype=torch.float32, device=scaled.device)
        remove = (filtered.cumsum(-1) > limits[:, None]) & (limits[:, None] < 1.0)
        filtered[:, 1:].masked_fill_(remove[:, :-1], 0.0)
        filtered /= filtered.sum(-1, keepdim=True)
        exact = torch.zeros_like(logits).scatter_(-1, ids, filtered)
        probs.index_copy_(0, indices, exact)


def _target_distributions(seqs, logits, facts):
    from flashinfer.sampling import top_k_renorm_probs, top_p_renorm_probs

    batch, width, vocab = logits.shape
    device = logits.device
    temps = torch.tensor(
        [1.0 if g else seq.temperature for seq, g in zip(seqs, facts.greedy, strict=True)],
        device=device, dtype=torch.float32,
    )
    scaled = (logits.float() / temps[:, None, None]).flatten(0, 1)
    probs = torch.softmax(scaled, dim=-1)
    ks = [
        1 if g else min(seq.top_k, vocab) if seq.top_k > 0 else vocab
        for seq, g in zip(seqs, facts.greedy, strict=True)
    ]
    ps = [1.0 if g else seq.top_p for seq, g in zip(seqs, facts.greedy, strict=True)]
    ambiguous = None
    if facts.any_top_k:
        top_k = torch.tensor(ks, dtype=torch.int32, device=device).repeat_interleave(width)
        probs = top_k_renorm_probs(probs, top_k)
        ambiguous = (probs > 0).sum(-1) > top_k
    if facts.any_top_p:
        top_p = torch.tensor(ps, dtype=torch.float32, device=device).repeat_interleave(width)
        filtered = top_p_renorm_probs(probs, top_p)
        included = filtered > 0
        mass = torch.where(included, probs, 0.0).sum(-1)
        last = torch.where(included, probs, torch.inf).amin(-1)
        # The reference includes the first token that takes mass strictly past p.
        epsilon = 4 * torch.finfo(torch.float32).eps
        undershoot = (mass <= top_p + epsilon) & ((probs > 0) & ~included).any(-1)
        overshoot = mass - last >= top_p - epsilon
        needs_correction = (top_p < 1.0) & (undershoot | overshoot)
        ambiguous = needs_correction if ambiguous is None else ambiguous | needs_correction
        probs = filtered
    if ambiguous is not None:
        _correct_filter_boundary(probs, scaled, ambiguous, ks, ps, width, facts.greedy)
    probs = probs.view(batch, width, vocab)
    if any(facts.greedy):
        # Resolve ties with the same first argmax as an entirely greedy batch.
        greedy = torch.tensor(facts.greedy, dtype=torch.bool, device=device)[:, None, None]
        target_ids = logits.argmax(-1, keepdim=True)
        probs.masked_fill_(greedy, 0.0)
        probs.scatter_(-1, target_ids, torch.where(greedy, 1.0, probs.gather(-1, target_ids)))
    return probs


def _sample_point_mass(target, anchors, drafts, lengths, generator):
    from sgl_kernel import tree_speculative_sampling_target_only

    batch, width, _ = target.shape
    device = target.device
    rows = torch.arange(batch * width, dtype=torch.long, device=device).view(batch, width)
    child = torch.arange(1, width + 1, dtype=torch.long, device=device)
    next_token = torch.where(child <= lengths[:, None], child, -1)
    next_sibling = torch.full_like(rows, -1)
    candidates = torch.cat((anchors[:, None], drafts), dim=1)
    gen_device = device if generator is None else generator.device
    uniforms = torch.rand((batch, width + 1), dtype=torch.float32, device=gen_device, generator=generator)
    uniforms = uniforms.to(device, non_blocking=True)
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


def _sample_explicit(target, drafts, lengths, draft_probs, generator):
    from flashinfer.sampling import chain_speculative_sampling

    batch, width, vocab = target.shape
    device = target.device
    ids = drafts.to(torch.int32)
    # A dummy point-mass draw at a short row's terminal column has the target
    # marginal, whether accepted or replaced. Later columns are discarded.
    q = torch.zeros((batch, width - 1, vocab), dtype=torch.float32, device=device)
    q.scatter_(-1, drafts.unsqueeze(-1), 1.0)
    active = torch.arange(width - 1, device=device) < lengths[:, None]
    if all(row is not None and row.shape == (width - 1, vocab) for row in draft_probs):
        explicit = torch.stack(draft_probs).to(q)
        q = torch.where(active.unsqueeze(-1), explicit, q)
    else:
        for row, row_probs in enumerate(draft_probs):
            if row_probs is not None:
                size = row_probs.size(0)
                dest = q[row, :size]
                dest.copy_(torch.where(active[row, :size, None], row_probs.to(dest), dest))
    rng = {}
    if generator is not None:
        if generator.device.type == "cpu":
            rng["seed"] = int(torch.randint(2**63 - 1, (), generator=generator, device="cpu"))
            rng["offset"] = 0
        else:
            rng["generator"] = generator
    tokens, _, accepted = chain_speculative_sampling(q, ids, target, **rng)
    return tokens, torch.minimum(accepted, lengths)


def _clip_eos(seqs, tokens, lengths, default_eos_token_ids):
    eos_rows = [
        () if seq.ignore_eos else resolve_eos_token_ids(seq.eos_token_ids, default_eos_token_ids)
        for seq in seqs
    ]
    max_eos = max(map(len, eos_rows))
    if max_eos == 0:
        return lengths
    eos = torch.tensor(
        [(*ids, *([-1] * (max_eos - len(ids)))) for ids in eos_rows], dtype=torch.long, device=tokens.device,
    )
    positions = torch.arange(1, tokens.size(1) + 1, device=tokens.device)
    matches = (tokens[:, :, None] == eos[:, None, :]) & (eos[:, None, :] >= 0)
    end = torch.where(matches.any(-1), positions, tokens.size(1)).amin(-1)
    return torch.minimum(lengths, end)


def _publish_outcomes(seqs, logits, tokens, kept, accepted, proposed, facts):
    batch, width, vocab = logits.shape
    payload = [torch.stack((kept, accepted, proposed), dim=1).long(), tokens.long()]
    max_logprobs = 0
    if facts.any_logprobs:
        max_logprobs = min(max(int(seq.logprobs or 0) for seq in seqs), vocab)
        logp = torch.log_softmax(logits.float(), dim=-1)
        emitted_logp = logp.gather(-1, tokens.long().clamp(min=0, max=vocab - 1).unsqueeze(-1)).squeeze(-1)
        payload.append(emitted_logp.contiguous().view(torch.int32).long())
        if max_logprobs:
            values, ids = torch.topk(logp, max_logprobs, dim=-1)
            payload.append(ids.flatten(1))
            payload.append(values.flatten(1).view(torch.int32).long())
    host = torch.cat(payload, dim=1).cpu()
    rows = host[:, :3 + width].tolist()
    token_lps = top_ids = top_lps = None
    if facts.any_logprobs:
        token_lps = host[:, 3 + width:3 + 2 * width].to(torch.int32).view(torch.float32).tolist()
        if max_logprobs:
            ids, values = host[:, 3 + 2 * width:].split(width * max_logprobs, dim=1)
            top_ids = ids.reshape(batch, width, max_logprobs).tolist()
            top_lps = values.to(torch.int32).view(torch.float32).reshape(batch, width, max_logprobs).tolist()
    outcomes = []
    for row, (seq, result) in enumerate(zip(seqs, rows, strict=True)):
        keep, accept, propose, *emitted = result
        logps = [] if seq.logprobs is None else token_lps[row][:keep]
        top = []
        if seq.logprobs is not None:
            top = [None] * keep
            if seq.logprobs > 0:
                top = [
                    dict(zip(ids[:seq.logprobs], values[:seq.logprobs], strict=True))
                    for ids, values in zip(top_ids[row][:keep], top_lps[row][:keep], strict=True)
                ]
        outcomes.append(VerificationOutcome(emitted[:keep], accept, propose, keep, logps, top))
    return outcomes


def verify_gpu_batch(
    seqs, logits, anchors, drafts, proposed, draft_probs, *, default_eos_token_ids, generator, tp_sync=None,
):
    _, width, vocab = logits.shape
    device = logits.device
    facts = SamplingFacts.inspect(seqs, vocab, draft_probs)
    budget = torch.tensor(
        [max(1, seq.max_tokens - seq.num_completion_tokens) for seq in seqs], dtype=torch.int32, device=device,
    )
    lengths = torch.minimum(proposed, budget - 1)
    positions = torch.arange(width - 1, dtype=torch.int32, device=device)
    valid = (drafts >= 0) & (drafts < vocab)
    if width > 1:
        first_invalid = torch.where(valid, width - 1, positions).amin(-1)
        lengths = torch.minimum(lengths, first_invalid)
    if facts.any_penalties:
        logits = _apply_penalties(seqs, logits, drafts)
    if facts.all_greedy:
        tokens = logits.argmax(-1)
        accepted = lengths
        if width > 1:
            first_mismatch = torch.where(drafts == tokens[:, :-1], width - 1, positions).amin(-1)
            accepted = torch.minimum(accepted, first_mismatch)
    else:
        target = _target_distributions(seqs, logits, facts)
        safe_drafts = drafts.clamp(0, vocab - 1)
        if facts.has_explicit_draft_probs and width > 1:
            tokens, accepted = _sample_explicit(target, safe_drafts, lengths, draft_probs, generator)
        else:
            tokens, accepted = _sample_point_mass(target, anchors, safe_drafts, lengths, generator)
    forced = [(row, resolve_forced_completion_token(seq, vocab)) for row, seq in enumerate(seqs)
              if getattr(seq, "benchmark_forced_token_ids", None) is not None]
    if forced:
        rows, values = torch.tensor(forced, dtype=torch.long, device=device).unbind(1)
        tokens[rows, 0] = values.to(tokens.dtype)
        accepted[rows] = 0
    kept = _clip_eos(seqs, tokens, accepted + 1, default_eos_token_ids)
    if tp_sync is not None:
        tp_sync.broadcast_accept(tokens, kept)
    accepted = torch.minimum(accepted, kept)
    return _publish_outcomes(seqs, logits, tokens, kept, accepted, proposed, facts)
