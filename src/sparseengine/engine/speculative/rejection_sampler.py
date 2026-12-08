"""Exact lossless verification and rejection sampling for speculative decoding.

Supports both:
- Greedy decoding (``temperature <= 1e-10``): exact argmax comparison producing
  bit-for-bit identical tokens to standard 1-token autoregressive decoding.
- Stochastic decoding (``temperature > 1e-10`` with optional ``top_p``,
  ``top_k``, ``presence_penalty``, ``repetition_penalty``): exact Leviathan /
  Chen rejection sampling for both point-mass proposals (greedy drafts) and explicit draft probability distributions (stochastic drafts).
"""
from __future__ import annotations

import torch

from sparseengine.sampling_params import resolve_eos_token_ids, resolve_forced_completion_token
from sparseengine.engine.sequence import Sequence
from sparseengine.engine.speculative.protocol import (
    GpuSpeculativeProposal,
    SpeculativeProposal,
    VerificationOutcome,
)


def _apply_penalties_1d(
    logits: torch.Tensor,
    *,
    presence_penalty: float,
    repetition_penalty: float,
    presence_seen: set[int],
    repetition_seen: set[int],
) -> torch.Tensor:
    if presence_penalty == 0.0 and repetition_penalty == 1.0:
        return logits
    out = logits.float().clone()
    vocab = int(out.shape[-1])
    if repetition_penalty != 1.0 and repetition_seen:
        ids = [t for t in repetition_seen if 0 <= t < vocab]
        if ids:
            idx = torch.tensor(ids, dtype=torch.long, device=out.device)
            vals = out.index_select(0, idx)
            vals = torch.where(
                vals > 0,
                vals / repetition_penalty,
                vals * repetition_penalty,
            )
            out.index_copy_(0, idx, vals)
    if presence_penalty != 0.0 and presence_seen:
        ids = [t for t in presence_seen if 0 <= t < vocab]
        if ids:
            idx = torch.tensor(ids, dtype=torch.long, device=out.device)
            out.index_add_(
                0,
                idx,
                torch.full(
                    (len(ids),),
                    -float(presence_penalty),
                    dtype=out.dtype,
                    device=out.device,
                ),
            )
    return out


def target_probabilities_1d(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
) -> torch.Tensor:
    """Compute the exact filtered target probability distribution for one step."""
    scaled = logits.float() / float(temperature)
    vocab_size = int(scaled.shape[-1])

    if top_k > 0 and top_k < vocab_size:
        top_vals, top_idx = torch.topk(scaled, k=int(top_k), dim=-1)
        if top_p < 1.0:
            sorted_vals, sorted_order = torch.sort(top_vals, descending=True)
            sorted_probs = torch.softmax(sorted_vals, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove = cum_probs > float(top_p)
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            sorted_probs = sorted_probs.masked_fill(remove, 0.0)
            denom = sorted_probs.sum()
            if denom > 0:
                sorted_probs = sorted_probs / denom
            else:
                sorted_probs = torch.zeros_like(sorted_probs)
                sorted_probs[0] = 1.0
            probs = torch.zeros(vocab_size, dtype=torch.float32, device=logits.device)
            kept_idx = top_idx.gather(0, sorted_order)
            probs.scatter_(0, kept_idx, sorted_probs)
            return probs
        top_probs = torch.softmax(top_vals, dim=-1)
        probs = torch.zeros(vocab_size, dtype=torch.float32, device=logits.device)
        probs.scatter_(0, top_idx, top_probs)
        return probs

    if top_p < 1.0:
        sorted_vals, sorted_idx = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_vals, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > float(top_p)
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        denom = sorted_probs.sum()
        if denom > 0:
            sorted_probs = sorted_probs / denom
        else:
            sorted_probs = torch.zeros_like(sorted_probs)
            sorted_probs[0] = 1.0
        probs = torch.zeros(vocab_size, dtype=torch.float32, device=logits.device)
        probs.scatter_(0, sorted_idx, sorted_probs)
        return probs

    return torch.softmax(scaled, dim=-1)


def _sample_from_probs(
    probs: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> int:
    total = float(probs.sum().item())
    if total <= 0.0 or not torch.isfinite(probs).all():
        return int(torch.argmax(probs).item())
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def _extract_step_logprobs(
    logits_1d: torch.Tensor,
    token_id: int,
    requested_top_logprobs: int | None,
) -> tuple[float | None, dict[int, float] | None]:
    if requested_top_logprobs is None:
        return None, None
    log_probs = torch.log_softmax(logits_1d.float(), dim=-1)
    token_lp = float(log_probs[token_id].item())
    k = int(requested_top_logprobs)
    if k <= 0:
        return token_lp, None
    vals, idxs = torch.topk(log_probs, k=min(k, int(log_probs.shape[-1])), dim=-1)
    top_dict = {int(i): float(v) for i, v in zip(idxs.tolist(), vals.tolist())}
    return token_lp, top_dict


def _verify_sequence_greedy_no_penalty(
    seq: Sequence,
    argmax_ids: list[int],
    draft_tokens: list[int],
    verify_logits: torch.Tensor,
    *,
    default_eos_token_ids: tuple[int, ...],
) -> VerificationOutcome:
    remaining_budget = max(1, int(seq.max_tokens) - int(seq.num_completion_tokens))
    request_eos = resolve_eos_token_ids(seq.eos_token_ids, default_eos_token_ids)
    effective_drafts = draft_tokens[: max(0, remaining_budget - 1)]

    emitted: list[int] = []
    token_lps: list[float | None] = []
    top_lps: list[dict[int, float] | None] = []
    accepted = 0
    wants_logprobs = seq.logprobs is not None

    for pos, draft_id in enumerate(effective_drafts):
        target_id = int(argmax_ids[pos])
        if target_id == int(draft_id):
            emitted.append(target_id)
            accepted += 1
            if wants_logprobs:
                lp, top = _extract_step_logprobs(verify_logits[pos], target_id, seq.logprobs)
                token_lps.append(lp)
                top_lps.append(top)
            if (not seq.ignore_eos and target_id in request_eos) or len(emitted) >= remaining_budget:
                return VerificationOutcome(
                    emitted_tokens=emitted,
                    accepted_draft_tokens=accepted,
                    proposed_draft_tokens=len(draft_tokens),
                    retained_kv_slots=len(emitted),
                    token_logprobs=token_lps,
                    top_logprobs=top_lps,
                )
        else:
            emitted.append(target_id)
            if wants_logprobs:
                lp, top = _extract_step_logprobs(verify_logits[pos], target_id, seq.logprobs)
                token_lps.append(lp)
                top_lps.append(top)
            return VerificationOutcome(
                emitted_tokens=emitted,
                accepted_draft_tokens=accepted,
                proposed_draft_tokens=len(draft_tokens),
                retained_kv_slots=len(emitted),
                token_logprobs=token_lps,
                top_logprobs=top_lps,
            )

    # All effective draft tokens were accepted; emit the bonus token at pos = len(effective_drafts).
    bonus_pos = len(effective_drafts)
    bonus_id = int(argmax_ids[bonus_pos])
    emitted.append(bonus_id)
    if wants_logprobs:
        lp, top = _extract_step_logprobs(verify_logits[bonus_pos], bonus_id, seq.logprobs)
        token_lps.append(lp)
        top_lps.append(top)
    return VerificationOutcome(
        emitted_tokens=emitted,
        accepted_draft_tokens=accepted,
        proposed_draft_tokens=len(draft_tokens),
        retained_kv_slots=len(emitted),
        token_logprobs=token_lps,
        top_logprobs=top_lps,
    )


def _verify_sequence_general(
    seq: Sequence,
    verify_logits: torch.Tensor,
    draft_tokens: list[int],
    draft_probs: torch.Tensor | None,
    *,
    default_eos_token_ids: tuple[int, ...],
    generator: torch.Generator | None = None,
) -> VerificationOutcome:
    remaining_budget = max(1, int(seq.max_tokens) - int(seq.num_completion_tokens))
    request_eos = resolve_eos_token_ids(seq.eos_token_ids, default_eos_token_ids)
    effective_drafts = draft_tokens[: max(0, remaining_budget - 1)]
    is_greedy = float(seq.temperature) <= 1e-10
    presence_penalty = float(getattr(seq, "presence_penalty", 0.0))
    repetition_penalty = float(getattr(seq, "repetition_penalty", 1.0))
    has_penalty = presence_penalty != 0.0 or repetition_penalty != 1.0

    presence_seen: set[int] = set()
    repetition_seen: set[int] = set()
    if has_penalty:
        if presence_penalty != 0.0 and getattr(seq, "_presence_penalty_tokens", None) is not None:
            presence_seen = set(seq._presence_penalty_tokens.seen)
        if repetition_penalty != 1.0 and getattr(seq, "_repetition_penalty_tokens", None) is not None:
            repetition_seen = set(seq._repetition_penalty_tokens.seen)

    emitted: list[int] = []
    token_lps: list[float | None] = []
    top_lps: list[dict[int, float] | None] = []
    accepted = 0
    wants_logprobs = seq.logprobs is not None
    vocab_size = int(verify_logits.shape[-1])

    def _draw_uniform() -> float:
        return float(
            torch.rand((), generator=generator, device="cpu", dtype=torch.float64).item()
        )

    for pos, draft_id in enumerate(effective_drafts):
        draft_id = int(draft_id)
        step_logits = _apply_penalties_1d(
            verify_logits[pos],
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            presence_seen=presence_seen,
            repetition_seen=repetition_seen,
        )
        if is_greedy:
            target_id = int(torch.argmax(step_logits).item())
            accept = target_id == draft_id
            chosen_id = target_id
        else:
            p = target_probabilities_1d(
                step_logits,
                temperature=seq.temperature,
                top_p=seq.top_p,
                top_k=seq.top_k,
            )
            if not (0 <= draft_id < vocab_size):
                accept = False
                chosen_id = _sample_from_probs(p, generator=generator)
            elif draft_probs is None:
                # Point-mass draft q(x) = 1_{x == draft_id}:
                # accept with probability p(draft_id); on reject, sample from
                # p with p(draft_id) zeroed and renormalized.
                p_draft = float(p[draft_id].item())
                u = _draw_uniform()
                if u < p_draft:
                    accept = True
                    chosen_id = draft_id
                else:
                    accept = False
                    residual = p.clone()
                    residual[draft_id] = 0.0
                    rem = float(residual.sum().item())
                    if rem > 1e-12:
                        residual.div_(rem)
                        chosen_id = _sample_from_probs(residual, generator=generator)
                    else:
                        chosen_id = draft_id
            else:
                q = draft_probs[pos].to(device=p.device, dtype=torch.float32)
                p_draft = float(p[draft_id].item())
                q_draft = float(q[draft_id].item())
                ratio = 1.0 if q_draft <= 0.0 and p_draft > 0.0 else (
                    0.0 if q_draft <= 0.0 else min(1.0, p_draft / q_draft)
                )
                u = _draw_uniform()
                if u < ratio:
                    accept = True
                    chosen_id = draft_id
                else:
                    accept = False
                    residual = torch.clamp(p - q, min=0.0)
                    rem = float(residual.sum().item())
                    if rem > 1e-12:
                        residual.div_(rem)
                        chosen_id = _sample_from_probs(residual, generator=generator)
                    else:
                        chosen_id = _sample_from_probs(p, generator=generator)

        emitted.append(chosen_id)
        if wants_logprobs:
            lp, top = _extract_step_logprobs(step_logits, chosen_id, seq.logprobs)
            token_lps.append(lp)
            top_lps.append(top)
        if has_penalty:
            if presence_penalty != 0.0:
                presence_seen.add(chosen_id)
            if repetition_penalty != 1.0:
                repetition_seen.add(chosen_id)

        if accept:
            accepted += 1
            if (not seq.ignore_eos and chosen_id in request_eos) or len(emitted) >= remaining_budget:
                return VerificationOutcome(
                    emitted_tokens=emitted,
                    accepted_draft_tokens=accepted,
                    proposed_draft_tokens=len(draft_tokens),
                    retained_kv_slots=len(emitted),
                    token_logprobs=token_lps,
                    top_logprobs=top_lps,
                )
        else:
            return VerificationOutcome(
                emitted_tokens=emitted,
                accepted_draft_tokens=accepted,
                proposed_draft_tokens=len(draft_tokens),
                retained_kv_slots=len(emitted),
                token_logprobs=token_lps,
                top_logprobs=top_lps,
            )

    # All effective drafts accepted; sample the bonus token at pos = len(effective_drafts).
    bonus_pos = len(effective_drafts)
    bonus_logits = _apply_penalties_1d(
        verify_logits[bonus_pos],
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
        presence_seen=presence_seen,
        repetition_seen=repetition_seen,
    )
    if is_greedy:
        bonus_id = int(torch.argmax(bonus_logits).item())
    else:
        p_bonus = target_probabilities_1d(
            bonus_logits,
            temperature=seq.temperature,
            top_p=seq.top_p,
            top_k=seq.top_k,
        )
        bonus_id = _sample_from_probs(p_bonus, generator=generator)

    emitted.append(bonus_id)
    if wants_logprobs:
        lp, top = _extract_step_logprobs(bonus_logits, bonus_id, seq.logprobs)
        token_lps.append(lp)
        top_lps.append(top)
    return VerificationOutcome(
        emitted_tokens=emitted,
        accepted_draft_tokens=accepted,
        proposed_draft_tokens=len(draft_tokens),
        retained_kv_slots=len(emitted),
        token_logprobs=token_lps,
        top_logprobs=top_lps,
    )


@torch.no_grad()
def verify_speculative_batch(
    seqs: list[Sequence],
    verify_logits: torch.Tensor,
    proposal: SpeculativeProposal | GpuSpeculativeProposal,
    *,
    default_eos_token_ids: tuple[int, ...] = (),
    generator: torch.Generator | None = None,
    tp_sync=None, workspace=None, on_publish=None,
) -> list[VerificationOutcome]:
    """Verify ``proposal`` against target logits ``[B * W, vocab]`` or ``[B, W, vocab]``."""
    batch_size = len(seqs)
    width = proposal.verify_width
    if verify_logits.ndim == 2:
        if int(verify_logits.shape[0]) < batch_size * width:
            raise ValueError(
                "verify_logits has fewer rows than batch_size * verify_width: "
                f"rows={verify_logits.shape[0]} expected>={batch_size * width}."
            )
        logits_3d = verify_logits[: batch_size * width].view(batch_size, width, -1)
    elif verify_logits.ndim == 3:
        if int(verify_logits.shape[0]) < batch_size or int(verify_logits.shape[1]) < width:
            raise ValueError(
                "verify_logits 3D shape is smaller than [batch_size, verify_width]: "
                f"shape={tuple(verify_logits.shape)} expected>=({batch_size}, {width})."
            )
        logits_3d = verify_logits[:batch_size, :width]
    else:
        raise ValueError(
            f"verify_logits must be 2D or 3D, got shape {tuple(verify_logits.shape)}."
        )

    publishing = [i for i, seq in enumerate(seqs) if getattr(seq, "should_publish_sample", True)]
    if len(publishing) != batch_size:
        outcomes = [VerificationOutcome([], 0, 0, 1) for _ in seqs]
        if not publishing:
            return outcomes
        active_rows = torch.tensor(publishing, dtype=torch.long, device=logits_3d.device)
        if isinstance(proposal, GpuSpeculativeProposal):
            active = GpuSpeculativeProposal(
                proposal.draft_tokens_gpu.index_select(0, active_rows),
                proposal.draft_counts_gpu.index_select(0, active_rows),
                proposal.anchors_gpu.index_select(0, active_rows),
                proposal.positions_gpu.index_select(0, active_rows), width,
                proposal.distribution.select_rows(active_rows) if proposal.distribution else None,
            )
        else:
            active = SpeculativeProposal(
                [proposal.draft_tokens[i] for i in publishing], width - 1,
                None if proposal.draft_probs is None else [proposal.draft_probs[i] for i in publishing],
            )
        sampled = verify_speculative_batch(
            [seqs[i] for i in publishing], logits_3d.index_select(0, active_rows), active,
            default_eos_token_ids=default_eos_token_ids, generator=generator, tp_sync=tp_sync, workspace=workspace,
        )
        for i, outcome in zip(publishing, sampled, strict=True):
            outcomes[i] = outcome
        return outcomes

    if logits_3d.is_cuda and seqs:
        from sparseengine.engine.speculative.gpu_rejection_sampling import verify_gpu_batch

        if isinstance(proposal, GpuSpeculativeProposal):
            return verify_gpu_batch(
                seqs, logits_3d, proposal.anchors_gpu, proposal.draft_tokens_gpu[:, :width - 1],
                proposal.draft_counts_gpu, proposal.distribution, default_eos_token_ids=default_eos_token_ids,
                generator=generator, tp_sync=tp_sync, workspace=workspace, on_publish=on_publish,
            )
        metadata = []
        for seq, drafts in zip(seqs, proposal.draft_tokens, strict=True):
            n = len(drafts)
            if n >= width:
                raise ValueError("Draft row exceeds the speculative verify width.")
            metadata.append((seq.decode_input_token, n, *drafts, *([-1] * (width - n - 1))))
        meta = torch.tensor(metadata, dtype=torch.long, device=logits_3d.device)
        return verify_gpu_batch(
            seqs, logits_3d, meta[:, 0], meta[:, 2:].contiguous(), meta[:, 1].int(), proposal.draft_probs,
            default_eos_token_ids=default_eos_token_ids, generator=generator,
        )

    all_fast_greedy = all(
        float(seq.temperature) <= 1e-10
        and float(getattr(seq, "presence_penalty", 0.0)) == 0.0
        and float(getattr(seq, "repetition_penalty", 1.0)) == 1.0
        for seq in seqs
    )
    if all_fast_greedy:
        # Single vectorized GPU argmax + single tiny [B, W] D2H transfer.
        argmax_batch = torch.argmax(logits_3d, dim=-1).tolist()
        outcomes = [
            _verify_sequence_greedy_no_penalty(
                seq,
                argmax_batch[i],
                proposal.draft_tokens[i],
                logits_3d[i],
                default_eos_token_ids=default_eos_token_ids,
            )
            for i, seq in enumerate(seqs)
        ]

    else:
        draft_probs_list = proposal.draft_probs
        outcomes = []
        for i, seq in enumerate(seqs):
            seq_draft_probs = None if draft_probs_list is None else draft_probs_list[i]
            outcomes.append(
                _verify_sequence_general(
                    seq, logits_3d[i], proposal.draft_tokens[i], seq_draft_probs,
                    default_eos_token_ids=default_eos_token_ids, generator=generator,
                )
            )
    for row, seq in enumerate(seqs):
        forced = resolve_forced_completion_token(seq, logits_3d.size(-1))
        if forced is None:
            continue
        presence = getattr(seq, "_presence_penalty_tokens", None)
        repetition = getattr(seq, "_repetition_penalty_tokens", None)
        logits = _apply_penalties_1d(
            logits_3d[row, 0], presence_penalty=seq.presence_penalty, repetition_penalty=seq.repetition_penalty,
            presence_seen=presence.seen if presence else set(), repetition_seen=repetition.seen if repetition else set(),
        )
        lp, top = _extract_step_logprobs(logits, forced, seq.logprobs)
        outcomes[row] = VerificationOutcome([forced], 0, 0, 1, [lp], [top])
    return outcomes
