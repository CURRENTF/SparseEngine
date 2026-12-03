"""Lossless speculative decoding engine components."""

from sparseengine.engine.speculative.protocol import (
    DraftProposer,
    SpeculativeProposal,
    SpeculativeStats,
    VerificationOutcome,
)
from sparseengine.engine.speculative.rejection_sampler import (
    target_probabilities_1d,
    verify_speculative_batch,
)
from sparseengine.engine.speculative.suffix_proposer import SuffixProposer

__all__ = [
    "DraftProposer",
    "SpeculativeProposal",
    "SpeculativeStats",
    "SuffixProposer",
    "VerificationOutcome",
    "target_probabilities_1d",
    "verify_speculative_batch",
]
