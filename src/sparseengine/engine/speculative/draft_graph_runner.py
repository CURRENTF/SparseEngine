"""Batch-keyed replay of the DFlash family draft forward and head."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from sparseengine.utils.log import logger


@dataclass
class DraftGraphState:
    anchors: torch.Tensor
    positions: torch.Tensor
    metadata: torch.Tensor
    page_table: torch.Tensor
    kv_seqlens: torch.Tensor
    write_slots: torch.Tensor
    cu_seqlens_q: torch.Tensor
    tokens: torch.Tensor
    confidences: torch.Tensor | None
    graph: torch.cuda.CUDAGraph


@dataclass(frozen=True)
class DraftGraphOutput:
    anchors: torch.Tensor
    positions: torch.Tensor
    tokens: torch.Tensor
    confidences: torch.Tensor | None


class DraftCudaGraphRunner:
    def __init__(self, proposer, capture_sizes, *, graph_pool, capture_stream):
        self.proposer = proposer
        self.store = proposer.store
        self.capture_sizes = tuple(sorted(capture_sizes))
        self.graph_pool = graph_pool
        self.capture_stream = capture_stream
        self.graphs: dict[int, DraftGraphState] = {}
        self.replay_count = 0

    def _prepare_view(self, state, seqs):
        pad = state.anchors.numel() - len(seqs)
        anchors = [seq.decode_input_token for seq in seqs] + [0] * pad
        positions = [seq.decode_input_position for seq in seqs] + [0] * pad
        state.anchors.copy_(torch.tensor(anchors, dtype=torch.long, device="cpu"), non_blocking=True)
        state.positions.copy_(torch.tensor(positions, dtype=torch.long, device="cpu"), non_blocking=True)
        return self.store.prepare_draft_attention_view_into(
            seqs, self.proposer.block_size,
            metadata_buf=state.metadata, page_table_buf=state.page_table,
            kv_seqlens_buf=state.kv_seqlens, write_slots_buf=state.write_slots,
            cu_seqlens_q=state.cu_seqlens_q,
        )

    @torch.inference_mode()
    def capture(self, batch):
        if batch in self.graphs:
            return
        if batch not in self.capture_sizes:
            raise ValueError(f"Unplanned draft graph batch size {batch}.")
        proposer = self.proposer
        block = proposer.block_size
        count = proposer.num_speculative_tokens
        device = proposer.device
        width = self.store.draft_context_capacity + block
        model = proposer.draft_model
        scheduler = proposer.confidence_scheduler
        use_conf = scheduler is not None and scheduler.enabled
        has_conf = use_conf and (model.markov_head is None or model.confidence_head is not None)
        state = DraftGraphState(
            anchors=torch.empty(batch, dtype=torch.long, device=device),
            positions=torch.empty(batch, dtype=torch.long, device=device),
            metadata=torch.empty((batch, 3), dtype=torch.int32, device=device),
            page_table=torch.empty((batch, width), dtype=torch.int32, device=device),
            kv_seqlens=torch.empty(batch, dtype=torch.int32, device=device),
            write_slots=torch.empty(batch * block, dtype=torch.long, device=device),
            cu_seqlens_q=torch.arange(0, (batch + 1) * block, block, dtype=torch.int32, device=device),
            # Outputs outlive graph-private workspaces shared with target verify.
            tokens=torch.empty((batch, count), dtype=torch.long, device=device),
            confidences=torch.empty((batch, count), dtype=torch.float32, device=device) if has_conf else None,
            graph=torch.cuda.CUDAGraph(),
        )
        view = self._prepare_view(state, ())
        current = torch.cuda.current_stream(device)
        self.capture_stream.wait_stream(current)
        with torch.cuda.stream(self.capture_stream):
            proposer.run_draft_block(state.anchors, state.positions, view, count)
            with torch.cuda.graph(state.graph, pool=self.graph_pool, stream=self.capture_stream):
                tokens, confidence = proposer.run_draft_block(state.anchors, state.positions, view, count)
                state.tokens.copy_(tokens)
                if state.confidences is not None:
                    state.confidences.copy_(confidence)
        current.wait_stream(self.capture_stream)
        self.graphs[batch] = state
        logger.info("Captured draft CUDA Graph: batch={} block={}.", batch, block)

    @torch.inference_mode()
    def run(self, seqs):
        real = len(seqs)
        batch = next((size for size in self.capture_sizes if size >= real), None)
        if real <= 0 or batch is None:
            raise ValueError(f"Draft batch {real} exceeds the captured capacity.")
        state = self.graphs[batch]
        self._prepare_view(state, seqs)
        state.graph.replay()
        self.replay_count += 1
        return DraftGraphOutput(
            state.anchors[:real], state.positions[:real], state.tokens[:real],
            None if state.confidences is None else state.confidences[:real],
        )

    def clear(self):
        self.graphs.clear()
