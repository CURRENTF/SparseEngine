"""Batch-keyed replay of the DFlash family draft forward and head."""
from __future__ import annotations

from dataclasses import dataclass

import torch

import sparseengine.platforms as platforms
from sparseengine.engine.speculative.protocol import DraftDistribution
from sparseengine.utils.log import logger


@dataclass
class DraftGraphState:
    anchors: torch.Tensor
    positions: torch.Tensor
    metadata: torch.Tensor
    greedy_mask: torch.Tensor
    step_temperatures: torch.Tensor
    host_temperatures: torch.Tensor
    host_anchors: torch.Tensor
    host_positions: torch.Tensor
    host_metadata: torch.Tensor
    page_table: torch.Tensor
    kv_seqlens: torch.Tensor
    write_slots: torch.Tensor
    cu_seqlens_q: torch.Tensor
    tokens: torch.Tensor
    confidences: torch.Tensor | None
    graph: torch.cuda.CUDAGraph
    distribution: DraftDistribution | None = None


@dataclass(frozen=True)
class DraftGraphOutput:
    anchors: torch.Tensor
    positions: torch.Tensor
    tokens: torch.Tensor
    confidences: torch.Tensor | None
    distribution: DraftDistribution | None


class DraftCudaGraphRunner:
    def __init__(self, proposer, capture_sizes, *, graph_pool, capture_stream):
        self.proposer = proposer
        self.store = proposer.store
        self.capture_sizes = tuple(sorted(capture_sizes))
        self.graph_pool = graph_pool
        self.capture_stream = capture_stream
        self.graphs: dict[int, DraftGraphState] = {}
        self.replay_count = 0

    def _prepare_view(self, state, seqs, feedback=None):
        real = len(seqs)
        allocator = getattr(self.store.manager, "_step_host_allocator", None)
        def stage(tensor):
            return allocator.acquire_host_tensor(tensor) if allocator is not None else tensor
        host_anchors, host_positions, host_temperatures = map(
            stage, (state.host_anchors, state.host_positions, state.host_temperatures))
        anchors_np = host_anchors.numpy()
        positions_np = host_positions.numpy()
        temperatures = host_temperatures.numpy()
        temperatures.fill(0)
        for row, seq in enumerate(seqs):
            temperatures[row] = getattr(seq, "temperature", 0.0)
            anchors_np[row] = seq.decode_input_token
            positions_np[row] = seq.decode_input_position
        if real < anchors_np.shape[0]:
            anchors_np[real:] = 0
            positions_np[real:] = 0
        non_blocking = host_anchors.is_pinned()
        state.step_temperatures.copy_(host_temperatures, non_blocking=non_blocking)
        torch.le(state.step_temperatures, 1e-10, out=state.greedy_mask)
        state.anchors.copy_(host_anchors, non_blocking=non_blocking)
        state.positions.copy_(host_positions, non_blocking=non_blocking)
        if feedback is not None:
            state.anchors[:real].copy_(feedback.anchors)
            state.positions[:real].copy_(feedback.positions)
        return self.store.prepare_draft_attention_view_into(
            seqs, self.proposer.block_size,
            metadata_buf=state.metadata, page_table_buf=state.page_table,
            kv_seqlens_buf=state.kv_seqlens, write_slots_buf=state.write_slots,
            cu_seqlens_q=state.cu_seqlens_q, host_metadata_buf=stage(state.host_metadata), feedback=feedback,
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
        pin_memory = device.type != "cpu" and platforms.current_platform.supports_pin_memory()
        width = self.store.draft_context_capacity + block
        model = proposer.draft_model
        scheduler = proposer.confidence_scheduler
        use_conf = scheduler is not None and scheduler.enabled
        has_conf = use_conf and (model.markov_head is None or model.confidence_head is not None)
        state = DraftGraphState(
            anchors=torch.empty(batch, dtype=torch.long, device=device),
            positions=torch.empty(batch, dtype=torch.long, device=device),
            metadata=torch.empty((batch, 3), dtype=torch.int32, device=device),
            greedy_mask=torch.empty(batch, dtype=torch.bool, device=device),
            step_temperatures=torch.empty(batch, dtype=torch.float32, device=device),
            host_temperatures=torch.empty(batch, dtype=torch.float32, device="cpu", pin_memory=pin_memory),
            host_anchors=torch.empty(batch, dtype=torch.long, device="cpu", pin_memory=pin_memory),
            host_positions=torch.empty(batch, dtype=torch.long, device="cpu", pin_memory=pin_memory),
            host_metadata=torch.empty((batch, 3), dtype=torch.int32, device="cpu", pin_memory=pin_memory),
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
            args = (state.anchors, state.positions, view, count, state.step_temperatures, state.greedy_mask)
            _, _, warm = proposer.sample_draft_block(*args)
            if warm is not None:
                state.distribution = DraftDistribution(
                    torch.empty_like(warm.values), None if warm.ids is None else torch.empty_like(warm.ids),
                )
            del warm
            with torch.cuda.graph(state.graph, pool=self.graph_pool, stream=self.capture_stream):
                tokens, confidence, distribution = proposer.sample_draft_block(*args)
                if distribution is not None:
                    state.distribution.values.copy_(distribution.values)
                    if distribution.ids is not None:
                        state.distribution.ids.copy_(distribution.ids)
                state.tokens.copy_(tokens)
                if state.confidences is not None:
                    state.confidences.copy_(confidence)
        current.wait_stream(self.capture_stream)
        self.graphs[batch] = state
        logger.info("Captured draft CUDA Graph: batch={} block={}.", batch, block)

    @torch.inference_mode()
    def run(self, seqs, feedback=None):
        real = len(seqs)
        batch = next((size for size in self.capture_sizes if size >= real), None)
        if real <= 0 or batch is None:
            raise ValueError(f"Draft batch {real} exceeds the captured capacity.")
        state = self.graphs[batch]
        self._prepare_view(state, seqs, feedback)
        state.graph.replay()
        self.replay_count += 1
        return DraftGraphOutput(
            state.anchors[:real], state.positions[:real], state.tokens[:real],
            None if state.confidences is None else state.confidences[:real],
            None if state.distribution is None else DraftDistribution(
                state.distribution.values[:real], None if state.distribution.ids is None else state.distribution.ids[:real],
            ),
        )

    def clear(self):
        self.graphs.clear()
