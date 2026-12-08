"""Consensus on speculative decisions within the attention tensor-parallel group."""
from __future__ import annotations

class SpeculativeTpSync:
    def __init__(self, group):
        self.group = group

    def broadcast_proposal(self, draft_tokens_gpu, draft_counts_gpu):
        if self.group.size > 1:
            self.group.broadcast(draft_tokens_gpu)
            self.group.broadcast(draft_counts_gpu)

    def broadcast_accept(self, emitted_tokens_gpu, retained_counts_gpu):
        if self.group.size > 1:
            self.group.broadcast(emitted_tokens_gpu)
            self.group.broadcast(retained_counts_gpu)
