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
    ) -> None:
        self.proposer = proposer
        self.max_batch_size = int(max_batch_size)
        self.runtime_state = runtime_state
        self.stats = SpeculativeStats()

    @property
    def verify_width(self) -> int:
        return int(self.proposer.num_speculative_tokens) + 1

    def propose_for_batch(self, seqs: list[Sequence]) -> SpeculativeProposal | GpuSpeculativeProposal | None:
        """Return a proposal for ``seqs`` or ``None`` to bypass to 1-token decode."""
        if not seqs or len(seqs) > self.max_batch_size:
            self.stats.bypass_steps += 1
            return None
        for seq in seqs:
            if (
                seq.is_recompute_decode
                or not bool(getattr(seq, "should_publish_sample", True))
                or getattr(seq, "benchmark_forced_token_ids", None) is not None
            ):
                self.stats.bypass_steps += 1
                return None
        if not self.runtime_state.can_verify_speculative_batch(seqs, self.verify_width):
            self.stats.bypass_steps += 1
            return None
        if getattr(self.proposer, "graph_runner", None) is not None:
            proposal = self.proposer.propose_gpu(seqs)
        else:
            proposal = self.proposer.propose(seqs)
        if proposal is None or isinstance(proposal, SpeculativeProposal) and not proposal.has_any_draft:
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
