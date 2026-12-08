"""DSpark-style confidence-scheduled dynamic verification length selector.

Instead of blindly verifying a full fixed draft block under high concurrency
(which wastes GPU compute on low-survival tail tokens once ``batch_size * W``
crosses the memory-bandwidth ridge), this scheduler estimates prefix survival
probabilities ``S_i(k) = prod_{j < k} conf_{i, j}`` and selects the verify
width ``W`` from captured graph buckets that maximizes expected accepted tokens
per unit step latency:

    score(W) = (sum_i (1 + sum_{k=1}^{W-1} S_i(k))) / T_cost(B, W)

where ``T_cost(B, W) = 1.0 + slope * max(0, B * W - ridge_tokens)``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from sparseengine.engine.speculative.protocol import SpeculativeProposal


@dataclass(frozen=True)
class ConfidenceScheduleDecision:
    selected_width: int
    expected_tokens_per_seq: float
    pruned_draft_tokens: int


class ConfidenceScheduler:
    """Hardware-aware DSpark confidence scheduler over captured verify widths."""

    def __init__(
        self,
        *,
        available_widths: tuple[int, ...] | list[int],
        enabled: bool = True,
        min_survival_threshold: float = 0.0,
        ridge_tokens: int = 32,
        compute_slope: float = 0.012,
    ) -> None:
        widths = sorted(set(int(w) for w in available_widths if int(w) >= 2))
        if not widths:
            raise ValueError(
                f"ConfidenceScheduler requires at least one verify width >= 2, got {available_widths}."
            )
        self.available_widths = tuple(widths)
        self.enabled = bool(enabled)
        self.min_survival_threshold = float(min_survival_threshold)
        self.ridge_tokens = int(ridge_tokens)
        self.compute_slope = float(compute_slope)
        self.published_width = None
        self.decision_stream = None
        self._decision_hosts = None
        self._decision_slot = 0
        self._last_width = None
        self._device_widths = None

    def prepare_device(self, device):
        self._device_widths = torch.tensor(self.available_widths, dtype=torch.int32, device=device)
        if device.type == "cuda" and self.enabled and len(self.available_widths) > 1:
            self._decision_hosts = torch.empty((2, 1), device="cpu", dtype=torch.int32, pin_memory=True)

    def reset_device_decision(self):
        self.published_width = None
        self._last_width = None

    def retire_device_decision(self, decision):
        if decision is not None:
            host, _ = decision
            self._last_width = int(host[0])

    def _step_cost(self, batch_size: int, width: int) -> float:
        total_tokens = int(batch_size) * int(width)
        excess = max(0, total_tokens - self.ridge_tokens)
        return 1.0 + self.compute_slope * float(excess)

    @staticmethod
    def prefix_survivals(confidences: list[float]) -> list[float]:
        surv: list[float] = []
        acc = 1.0
        for c in confidences:
            c_clamped = 0.0 if c < 0.0 else (1.0 if c > 1.0 else float(c))
            acc *= c_clamped
            surv.append(acc)
        return surv

    def schedule(
        self,
        proposal: SpeculativeProposal,
        confidences: list[list[float]] | None,
        *,
        max_allowed_width: int | None = None,
    ) -> tuple[SpeculativeProposal, ConfidenceScheduleDecision]:
        """Select optimal verify width and trim draft tokens accordingly."""
        widths = self.available_widths
        if max_allowed_width is not None:
            widths = tuple(width for width in widths if width <= max_allowed_width)
        if not widths:
            raise ValueError("The verify capacity does not cover a captured width.")
        batch_size = len(proposal.draft_tokens)
        if not self.enabled or batch_size == 0 or len(self.available_widths) == 1:
            if max_allowed_width is not None and proposal.verify_width > widths[-1]:
                keep = widths[-1] - 1
                proposal = SpeculativeProposal(
                    [drafts[:keep] for drafts in proposal.draft_tokens], keep,
                    None if proposal.draft_probs is None else [
                        q[:keep] if q is not None else None for q in proposal.draft_probs
                    ],
                )
            return (
                proposal,
                ConfidenceScheduleDecision(
                    selected_width=proposal.verify_width,
                    expected_tokens_per_seq=1.0,
                    pruned_draft_tokens=0,
                ),
            )

        # Build per-sequence survival curves and apply survival-threshold
        # pruning first so verify width selection never pays for pruned tails.
        survivals: list[list[float]] = []
        pruned_drafts: list[list[int]] = []
        thr = self.min_survival_threshold
        for i, drafts in enumerate(proposal.draft_tokens):
            if confidences is not None and i < len(confidences) and confidences[i]:
                s = self.prefix_survivals(confidences[i][: len(drafts)])
            else:
                s = [0.72 ** (j + 1) for j in range(len(drafts))]
            if thr > 0.0 and drafts:
                cut = 0
                for j in range(len(drafts)):
                    if j < len(s) and s[j] >= thr:
                        cut = j + 1
                    else:
                        break
                drafts_kept = drafts[:cut]
                s_kept = s[:cut]
            else:
                drafts_kept = drafts
                s_kept = s
            pruned_drafts.append(drafts_kept)
            survivals.append(s_kept)

        max_surviving = max((len(d) for d in pruned_drafts), default=0)
        if max_surviving == 0:
            pruned = sum(len(d) for d in proposal.draft_tokens)
            return (
                SpeculativeProposal(
                    draft_tokens=[[] for _ in proposal.draft_tokens],
                    max_draft_tokens=widths[0] - 1,
                    draft_probs=(
                        None
                        if proposal.draft_probs is None
                        else [None for _ in proposal.draft_probs]
                    ),
                ),
                ConfidenceScheduleDecision(
                    selected_width=widths[0],
                    expected_tokens_per_seq=1.0,
                    pruned_draft_tokens=pruned,
                ),
            )

        best_w = widths[-1]
        best_score = -1.0
        best_exp_per_seq = 1.0

        for w in widths:
            k = w - 1
            if k <= 0:
                continue
            total_expected = 0.0
            for s in survivals:
                total_expected += 1.0 + sum(s[:k])
            score = total_expected / self._step_cost(batch_size, w)
            if score > best_score:
                best_score = score
                best_w = w
                best_exp_per_seq = total_expected / float(batch_size)
            if k >= max_surviving:
                break

        # Roofline guard: if batch compute cost outweighs expected token gain
        # (e.g. high temperature + large batch), bypass speculation for this step.
        if batch_size >= 4 and (best_score / float(batch_size)) < 1.05:
            pruned = sum(len(d) for d in proposal.draft_tokens)
            return (
                SpeculativeProposal(
                    draft_tokens=[[] for _ in proposal.draft_tokens],
                    max_draft_tokens=widths[0] - 1,
                    draft_probs=(
                        None
                        if proposal.draft_probs is None
                        else [None for _ in proposal.draft_probs]
                    ),
                ),
                ConfidenceScheduleDecision(
                    selected_width=widths[0],
                    expected_tokens_per_seq=1.0,
                    pruned_draft_tokens=pruned,
                ),
            )

        k_eff = best_w - 1
        trimmed_drafts: list[list[int]] = []
        pruned = 0
        for orig, kept in zip(proposal.draft_tokens, pruned_drafts):
            final = kept[:k_eff]
            pruned += len(orig) - len(final)
            trimmed_drafts.append(final)

        trimmed_probs = None
        if proposal.draft_probs is not None:
            trimmed_probs = [
                (
                    None
                    if p is None or len(trimmed_drafts[i]) == 0
                    else p[: len(trimmed_drafts[i])]
                )
                for i, p in enumerate(proposal.draft_probs)
            ]

        new_proposal = SpeculativeProposal(
            draft_tokens=trimmed_drafts,
            max_draft_tokens=k_eff,
            draft_probs=trimmed_probs,
        )
        return (
            new_proposal,
            ConfidenceScheduleDecision(
                selected_width=best_w,
                expected_tokens_per_seq=best_exp_per_seq,
                pruned_draft_tokens=pruned,
            ),
        )

    def schedule_gpu(self, counts, confidences, max_draft_tokens, *, max_allowed_width=None,
                     lagged=False, use_retired_decision=False):
        """Select the same width from survival curves without reading draft tokens."""
        widths_cpu = self.available_widths
        if max_allowed_width is not None:
            widths_cpu = tuple(width for width in widths_cpu if width <= max_allowed_width)
        if not widths_cpu:
            raise ValueError("The verify capacity does not cover a captured width.")
        if not self.enabled or len(self.available_widths) == 1:
            width = max_draft_tokens + 1 if max_allowed_width is None else widths_cpu[-1]
            return counts.clamp_max(width - 1), width
        device = counts.device
        batch_size = counts.numel()
        if confidences is None:
            confidences = torch.full(
                (batch_size, max_draft_tokens), 0.72, dtype=torch.float64, device=device,
            )
        survival = confidences.clamp(0, 1).cumprod(-1, dtype=torch.float64)
        positions = torch.arange(max_draft_tokens, device=device)
        eligible = positions < counts[:, None]
        if self.min_survival_threshold > 0:
            eligible &= survival >= self.min_survival_threshold
            counts = eligible.sum(-1, dtype=torch.int32)
        survival = torch.where(eligible, survival, 0.0).sum(0)
        if self._device_widths is None:
            self.prepare_device(device)
        widths = self._device_widths[:len(widths_cpu)]
        excess = (batch_size * widths - self.ridge_tokens).clamp_min(0)
        costs = 1.0 + self.compute_slope * excess.double()
        expected = batch_size + (survival * (positions < widths[:, None] - 1)).sum(-1)
        max_count = counts.max()
        previous_limits = torch.cat((widths.new_zeros(1), widths[:-1] - 1))
        scores = torch.where(previous_limits < max_count, expected / costs, -1.0)
        best = scores.argmax().view(1)
        selected = widths.gather(0, best)
        allowed = max_count > 0
        if batch_size >= 4:
            allowed = allowed & (scores.gather(0, best) / batch_size >= 1.05)
        decision = torch.where(allowed, selected, 0)
        if lagged:
            previous = self.published_width
            if previous is not None and not use_retired_decision:
                last, ready = previous
                if ready.query():
                    self._last_width = int(last[0])
            self._decision_slot ^= 1
            host = self._decision_hosts[self._decision_slot]
            stream = self.decision_stream or torch.cuda.current_stream(device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                host.copy_(decision, non_blocking=True)
                decision.record_stream(stream)
                self.published_width = host, stream.record_event()
            width = widths_cpu[-1]
            if self._last_width is not None:
                width = max((w for w in widths_cpu if w <= self._last_width), default=0)
            if width == 0 and use_retired_decision:
                # This proposal will not produce a retirement. Let the next
                # submission start with the widest admissible bucket again.
                self._last_width = None
        else:
            width = int(decision.item())
        return counts.clamp_max(max(0, width - 1)), width


def build_verify_width_buckets(max_draft_tokens: int) -> tuple[int, ...]:
    """Return compact sorted verify widths covering [2 .. max_draft_tokens + 1]."""
    max_w = int(max_draft_tokens) + 1
    candidates = [w for w in (2, 4, 8, 12, 16, 24, 32) if w < max_w]
    candidates.append(max_w)
    return tuple(sorted(set(candidates)))
