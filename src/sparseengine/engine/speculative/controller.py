"""Proposal and telemetry for the model runner's speculative step."""
from __future__ import annotations

from sparseengine.engine.sequence import Sequence
from sparseengine.engine.speculative.protocol import (
    DraftProposer,
    GpuSpeculativeProposal,
    SpeculativeProposal,
    SpeculativeStats,
    VerificationOutcome,
)


class SpeculativeController:
    """Owns draft proposal, eligibility checks, and speculative telemetry."""

    def __init__(
        self,
        *,
        proposer: DraftProposer,
        max_batch_size: int,
        runtime_state,
        available_widths: tuple[int, ...] = (),
    ) -> None:
        self.proposer = proposer
        self.max_batch_size = int(max_batch_size)
        self.runtime_state = runtime_state
        self.available_widths = available_widths or (self.verify_width,)
        self.stats = SpeculativeStats()

    @property
    def verify_width(self) -> int:
        return int(self.proposer.num_speculative_tokens) + 1

    def propose_for_batch(
        self, seqs: list[Sequence], *, reserved_decode_slots=0,
    ) -> SpeculativeProposal | GpuSpeculativeProposal | None:
        """Return a proposal for ``seqs`` or ``None`` to bypass to 1-token decode."""
        if not seqs or len(seqs) > self.max_batch_size:
            self.stats.bypass_steps += 1
            return None
        capacity = self.runtime_state.max_verifiable_width(
            seqs, self.verify_width, reserved_decode_slots=reserved_decode_slots,
        )
        width = max((width for width in self.available_widths if width <= capacity), default=0)
        if not width:
            self.stats.bypass_steps += 1
            return None
        store = getattr(self.proposer, "store", None)
        budgets = [
            min(width - 1, max(0, seq.max_tokens - seq.num_completion_tokens - 1))
            if (
                not seq.is_recompute_decode and seq.should_publish_sample
                and seq.benchmark_forced_token_ids is None
                and (store is None or store.has_context(seq.seq_id))
            ) else 0
            for seq in seqs
        ]
        if not any(budgets):
            self.stats.bypass_steps += 1
            return None
        if getattr(self.proposer, "graph_runner", None) is not None:
            proposal = self.proposer.propose_gpu(seqs, draft_budgets=budgets, max_allowed_width=width)
        else:
            proposal = self.proposer.propose(seqs, draft_budgets=budgets, max_allowed_width=width)
        if proposal is None or (isinstance(proposal, SpeculativeProposal) and not proposal.has_any_draft):
            self.stats.bypass_steps += 1
            return None
        return proposal

    def record_outcomes(
        self,
        seqs: list[Sequence],
        outcomes: list[VerificationOutcome],
    ) -> None:
        self.stats.verify_steps += 1
        self.stats.verified_sequences += len(outcomes)
        for outcome in outcomes:
            self.stats.total_proposed_tokens += int(outcome.proposed_draft_tokens)
            self.stats.total_accepted_draft_tokens += int(outcome.accepted_draft_tokens)
            self.stats.total_emitted_tokens += len(outcome.emitted_tokens)
        self.proposer.on_verify_commit(seqs, outcomes)

    def on_sequence_finished(self, seq_id: int) -> None:
        self.proposer.on_sequence_finished(int(seq_id))
