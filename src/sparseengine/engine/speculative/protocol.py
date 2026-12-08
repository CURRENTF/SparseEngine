"""Data contracts and interfaces for lossless speculative decoding."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import torch

from sparseengine.engine.sequence import Sequence


@dataclass(slots=True)
class SpeculativeProposal:
    """Draft tokens proposed for one decode batch.

    ``draft_tokens[i]`` contains ``0 <= m_i <= max_draft_tokens`` candidate
    tokens following ``seqs[i].decode_input_token``.
    ``draft_probs`` is optional; when provided, ``draft_probs[i]`` has shape
    ``[m_i, vocab_size]`` in float32 (exact draft distributions for stochastic
    rejection sampling). When ``None``, each draft token represents a point-mass
    proposal ``q(x) = 1_{x == d}`` (exact for greedy and lossless delta
    rejection sampling for stochastic).
    """

    draft_tokens: list[list[int]]
    max_draft_tokens: int
    draft_probs: list[torch.Tensor | None] | None = None

    @property
    def verify_width(self) -> int:
        return int(self.max_draft_tokens) + 1

    @property
    def has_any_draft(self) -> bool:
        return any(len(tokens) > 0 for tokens in self.draft_tokens)


@dataclass(slots=True)
class DraftDistribution:
    """Selector support probabilities, or DSpark temperature-unscaled local logits."""

    values: torch.Tensor
    ids: torch.Tensor | None = None

    def select_rows(self, rows):
        return DraftDistribution(
            self.values.index_select(0, rows),
            None if self.ids is None else self.ids.index_select(0, rows),
        )


@dataclass(slots=True)
class GpuSpeculativeProposal:
    """A verified-width proposal with GPU-resident inputs and per-request lengths."""

    draft_tokens_gpu: torch.Tensor
    draft_counts_gpu: torch.Tensor
    anchors_gpu: torch.Tensor
    positions_gpu: torch.Tensor
    verify_width: int
    distribution: DraftDistribution | None = None

    # Upper-bound reserved tail from the preceding, unretired iteration.
    previous_shortfall: torch.Tensor | None = None

    def __post_init__(self):
        tokens = self.draft_tokens_gpu
        counts, anchors, positions = self.draft_counts_gpu, self.anchors_gpu, self.positions_gpu
        if tokens.ndim != 2 or tokens.dtype != torch.long or not tokens.is_cuda or tokens.stride(1) != 1:
            raise ValueError("GPU draft tokens must be CUDA int64 [batch, slots] with contiguous rows.")
        if not 1 <= self.verify_width <= tokens.size(1) + 1:
            raise ValueError("GPU verify width exceeds the proposed token capacity.")
        for tensor, dtype in ((counts, torch.int32), (anchors, torch.long), (positions, torch.long)):
            if (tensor.device != tokens.device or tensor.shape != (tokens.size(0),)
                    or tensor.dtype != dtype or not tensor.is_contiguous()):
                raise ValueError("GPU proposal metadata must match the draft batch and device.")

    def __len__(self) -> int:
        return self.draft_counts_gpu.numel()


@dataclass(slots=True)
class VerificationOutcome:
    """Lossless verification result for one sequence in a verify batch."""

    emitted_tokens: list[int]
    accepted_draft_tokens: int
    proposed_draft_tokens: int
    retained_kv_slots: int
    token_logprobs: list[float | None] = field(default_factory=list)
    top_logprobs: list[dict[int, float] | None] = field(default_factory=list)


@dataclass
class SpeculativeStats:
    """Cumulative runtime telemetry for speculative decoding."""

    verify_steps: int = 0
    bypass_steps: int = 0
    verified_sequences: int = 0
    total_proposed_tokens: int = 0
    total_accepted_draft_tokens: int = 0
    total_emitted_tokens: int = 0

    @property
    def mean_acceptance_rate(self) -> float:
        if self.total_proposed_tokens <= 0:
            return 0.0
        return float(self.total_accepted_draft_tokens) / float(self.total_proposed_tokens)

    @property
    def mean_tokens_per_verify_step(self) -> float:
        if self.verify_steps <= 0:
            return 0.0
        return float(self.total_emitted_tokens) / float(self.verify_steps)

    def as_dict(self) -> dict[str, int | float]:
        return {
            "verify_steps": int(self.verify_steps),
            "verified_sequences": self.verified_sequences,
            "avg_accept_len": self.total_emitted_tokens / self.verified_sequences if self.verified_sequences else 0.0,
            "bypass_steps": int(self.bypass_steps),
            "bypass_rate": self.bypass_steps / max(1, self.verify_steps + self.bypass_steps),
            "total_proposed_tokens": int(self.total_proposed_tokens),
            "total_accepted_draft_tokens": int(self.total_accepted_draft_tokens),
            "total_emitted_tokens": int(self.total_emitted_tokens),
            "mean_acceptance_rate": self.mean_acceptance_rate,
            "mean_tokens_per_verify_step": self.mean_tokens_per_verify_step,
        }


@runtime_checkable
class DraftProposer(Protocol):
    """Protocol implemented by fixed-block speculative draft proposers."""

    name: str
    num_speculative_tokens: int

    def propose(
        self, seqs: list[Sequence], *, draft_budgets: list[int] | None = None,
        max_allowed_width: int | None = None,
    ) -> GpuSpeculativeProposal | None: ...

    def on_verify_commit(
        self,
        seqs: list[Sequence],
        outcomes: list[VerificationOutcome],
    ) -> None: ...

    def on_sequence_finished(self, seq_id: int) -> None: ...
