"""Lifecycle contract for auxiliary state participating in speculative verification."""

from typing import Protocol

import torch

from sparseengine.engine.sequence import Sequence


class VerifyParticipant(Protocol):
    def can_verify_batch(self, seqs: list[Sequence], width: int) -> bool: ...

    def begin_verify(
        self,
        seqs: list[Sequence],
        *,
        verify_width: int,
        graph_batch_size: int,
        device: torch.device,
    ) -> None: ...

    def commit_verify(self, seqs: list[Sequence], retained_counts: list[int]) -> None: ...

    def rollback_verify(self) -> None: ...

    def free_seq(self, seq_id: int) -> None: ...
