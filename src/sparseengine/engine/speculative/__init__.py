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

__all__ = [
    "DraftProposer",
    "SpeculativeProposal",
    "SpeculativeStats",
    "VerificationOutcome",
    "target_probabilities_1d",
    "verify_speculative_batch",
]
