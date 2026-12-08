"""Fixed-shape multi-token speculative verification runner with CUDA Graph support."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

import sparseengine.platforms as platforms
from sparseengine.configs.cuda_graph import _select_decode_cuda_graph_batch_size
from sparseengine.engine.sequence import Sequence
from sparseengine.engine.speculative.protocol import GpuSpeculativeProposal, SpeculativeProposal
from sparseengine.utils.context import get_context, set_context
from sparseengine.utils.log import logger
from sparseengine.utils.profiler import cpu_timing


def verify_batch_buckets(max_batch):
    if max_batch <= 0:
        raise ValueError("Speculative verify capacity must be positive.")
    return [size for size in (1, 2, 4, 8, 16, 32, 64) if size < max_batch] + [max_batch]


@dataclass(frozen=True)
class VerifyGraphKey:
    batch_size: int
    verify_width: int
    return_hidden_states: bool = False


@dataclass
class VerifyGraphBuffers:
    batch_capacity: int
    verify_width: int
    input_ids: torch.Tensor
    positions: torch.Tensor
    slot_mapping: torch.Tensor
    context_lens: torch.Tensor
    req_indices: torch.Tensor
    active_mask: torch.Tensor
    cu_seqlens_q: torch.Tensor
    host_input_ids: torch.Tensor
    host_positions: torch.Tensor
    host_context_lens: torch.Tensor
    host_req_indices: torch.Tensor
    host_active_mask: torch.Tensor

    @classmethod
    def allocate(
        cls,
        *,
        batch_capacity: int,
        verify_width: int,
        device: torch.device,
        pin_memory: bool,
    ) -> VerifyGraphBuffers:
        b = int(batch_capacity)
        w = int(verify_width)
        total = b * w
        cu_seqlens_q = torch.arange(
            0, (b + 1) * w, w, dtype=torch.int32, device=device
        )
        return cls(
            batch_capacity=b,
            verify_width=w,
            input_ids=torch.empty(total, dtype=torch.int64, device=device),
            positions=torch.empty(total, dtype=torch.int64, device=device),
            slot_mapping=torch.empty(total, dtype=torch.int32, device=device),
            context_lens=torch.empty(b, dtype=torch.int32, device=device),
            req_indices=torch.empty(b, dtype=torch.int32, device=device),
            active_mask=torch.empty(b, dtype=torch.bool, device=device),
            cu_seqlens_q=cu_seqlens_q,
            host_input_ids=torch.empty(total, dtype=torch.int64, pin_memory=pin_memory),
            host_positions=torch.empty(total, dtype=torch.int64, pin_memory=pin_memory),
            host_context_lens=torch.empty(b, dtype=torch.int32, pin_memory=pin_memory),
            host_req_indices=torch.empty(b, dtype=torch.int32, pin_memory=pin_memory),
            host_active_mask=torch.empty(b, dtype=torch.bool, pin_memory=pin_memory),
        )


@dataclass
class VerifyGraphState:
    key: VerifyGraphKey
    context_capacity: int
    buffers: VerifyGraphBuffers
    graph: torch.cuda.CUDAGraph | None = None
    logits: torch.Tensor | None = None
    hidden_states: torch.Tensor | None = None
    captured_features: torch.Tensor | None = None
    keepalive: list[object] = field(default_factory=list)


class SpeculativeVerifyGraphRunner:
    """Executes multi-token causal verify forwards via CUDA Graph or eager mode."""

    def __init__(
        self,
        *,
        runtime_state,
        sparse_controller,
        run_verify_model: Callable[
            [torch.Tensor, torch.Tensor, bool],
            tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
        ],
        capture_sizes: list[int],
        verify_width: int,
        context_capacity: int,
        capture_hidden_layer_ids: tuple[int, ...] | None = None,
        graph_pool=None,
        capture_stream=None,
    ) -> None:
        self.runtime_state = runtime_state
        self.cache_manager = runtime_state.cache_manager
        self.sparse_controller = sparse_controller
        self.run_verify_model = run_verify_model
        self.capture_sizes = sorted(set(int(s) for s in capture_sizes if int(s) > 0))
        if not self.capture_sizes:
            raise ValueError(
                f"SpeculativeVerifyGraphRunner requires positive capture_sizes, got {capture_sizes}."
            )
        self.verify_width = int(verify_width)
        self.context_capacity = int(context_capacity)
        self.capture_hidden_layer_ids = (
            tuple(int(i) for i in capture_hidden_layer_ids)
            if capture_hidden_layer_ids
            else None
        )
        self._initial_graph_pool = graph_pool
        self.graph_pool = graph_pool
        self.capture_stream = capture_stream
        self.platform = platforms.current_platform
        self._graphs: dict[VerifyGraphKey, VerifyGraphState] = {}
        self.capture_count = 0
        self.replay_count = 0
        self.eager_count = 0

    def _select_graph_batch_size(self, real_batch_size: int) -> int:
        return _select_decode_cuda_graph_batch_size(real_batch_size, self.capture_sizes)

    def _get_or_alloc_state(
        self,
        *,
        batch_size: int,
        verify_width: int,
        return_hidden_states: bool,
    ) -> VerifyGraphState:
        key = VerifyGraphKey(
            batch_size=int(batch_size),
            verify_width=int(verify_width),
            return_hidden_states=bool(return_hidden_states),
        )
        state = self._graphs.get(key)
        if state is not None:
            return state
        device = getattr(
            self.cache_manager,
            "device",
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        pin_memory = bool(
            device.type != "cpu" and self.platform.supports_pin_memory()
        )
        buffers = VerifyGraphBuffers.allocate(
            batch_capacity=key.batch_size,
            verify_width=key.verify_width,
            device=device,
            pin_memory=pin_memory,
        )
        state = VerifyGraphState(
            key=key,
            context_capacity=self.context_capacity,
            buffers=buffers,
        )
        self._graphs[key] = state
        return state

    def _prepare_step(
        self,
        state: VerifyGraphState,
        seqs: list[Sequence],
        draft_tokens_batch: list[list[int]] | GpuSpeculativeProposal,
        *,
        publish_slots_outside_graph: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        buf = state.buffers
        allocator = getattr(self.cache_manager, "_step_host_allocator", None)
        def stage(tensor):
            return allocator.acquire_host_tensor(tensor) if allocator is not None else tensor
        self.cache_manager.set_decode_static_max_context_len(state.context_capacity)
        input_ids, positions = self.runtime_state.begin_verify_step(
            seqs,
            draft_tokens_batch,
            verify_width=state.key.verify_width,
            input_ids=buf.input_ids,
            positions=buf.positions,
            slot_mapping=buf.slot_mapping,
            context_lens=buf.context_lens,
            req_indices=buf.req_indices,
            active_mask=buf.active_mask,
            host_input_ids=stage(buf.host_input_ids),
            host_positions=stage(buf.host_positions),
            host_context_lens=stage(buf.host_context_lens),
            host_req_indices=stage(buf.host_req_indices),
            host_active_mask=stage(buf.host_active_mask),
            context_capacity=state.context_capacity,
            publish_slots_outside_graph=publish_slots_outside_graph,
        )
        set_context(
            False,
            cu_seqlens_q=buf.cu_seqlens_q,
            cache_manager=self.cache_manager,
            seqs=seqs,
            recurrent_state_manager=self.runtime_state.recurrent_state_manager,
            verify_width=state.key.verify_width,
            moe_token_metadata=(state.key.batch_size * state.key.verify_width, None),
            capture_hidden_layer_ids=self.capture_hidden_layer_ids,
        )
        self.cache_manager.set_decode_static_max_context_len(state.context_capacity)
        get_context().sparse_controller = self.sparse_controller
        self.sparse_controller.prepare_forward(seqs, False)
        return input_ids, positions

    def _run_graph_body(
        self,
        state: VerifyGraphState,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        buf = state.buffers
        ctx = get_context()
        if self.capture_hidden_layer_ids:
            ctx.captured_hidden_states = []
        self.runtime_state.prepare_verify_graph_in(
            req_indices=buf.req_indices,
            context_lens=buf.context_lens,
            slot_mapping=buf.slot_mapping,
            active_mask=buf.active_mask,
            verify_width=state.key.verify_width,
        )
        return self.run_verify_model(
            buf.input_ids,
            buf.positions,
            state.key.return_hidden_states,
        )

    @cpu_timing.timed
    def run(
        self,
        seqs: list[Sequence],
        proposal: SpeculativeProposal | GpuSpeculativeProposal,
        *,
        use_cuda_graph: bool = True,
        return_hidden_states: bool = False,
        replay_after_capture: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        real_batch = len(seqs)
        width = proposal.verify_width
        drafts = proposal if isinstance(proposal, GpuSpeculativeProposal) else proposal.draft_tokens
        graph_batch = self._select_graph_batch_size(real_batch)
        state = self._get_or_alloc_state(
            batch_size=graph_batch,
            verify_width=width,
            return_hidden_states=return_hidden_states,
        )
        device = state.buffers.input_ids.device
        real_tokens = real_batch * width

        if not use_cuda_graph or device.type != "cuda":
            self._prepare_step(
                state,
                seqs,
                drafts,
                publish_slots_outside_graph=True,
            )
            logits, hidden, features = self.run_verify_model(
                state.buffers.input_ids,
                state.buffers.positions,
                return_hidden_states,
            )
            self.eager_count += 1
            return (
                logits[:real_tokens],
                None if hidden is None else hidden[:real_tokens],
                None if features is None else features[:real_tokens],
            )

        self._prepare_step(
            state,
            seqs,
            drafts,
            publish_slots_outside_graph=False,
        )
        if state.graph is None:
            # One eager warmup pass on the capture stream primes FA3 / Triton metadata
            # and avoids lazy allocator side-effects inside CUDA Graph capture.
            stream = self.capture_stream
            if stream is None:
                stream = torch.cuda.Stream(device=device)
            current = torch.cuda.current_stream(device=device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self._run_graph_body(state)
            stream.synchronize()
            get_context().attention_validation_scope = object()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.graph_pool, stream=stream):
                logits, hidden, features = self._run_graph_body(state)
            stream.synchronize()
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            state.graph = graph
            state.logits = logits
            state.hidden_states = hidden
            state.captured_features = features
            self.capture_count += 1
            logger.info(
                "Captured speculative verify CUDA Graph: batch={} width={} return_hidden={}",
                graph_batch,
                width,
                return_hidden_states,
            )
            if replay_after_capture:
                state.graph.replay()
                self.replay_count += 1
        else:
            state.graph.replay()
            self.replay_count += 1

        assert state.logits is not None
        return (
            state.logits[:real_tokens],
            None if state.hidden_states is None else state.hidden_states[:real_tokens],
            None if state.captured_features is None else state.captured_features[:real_tokens],
        )

    def clear(self) -> None:
        for state in self._graphs.values():
            state.graph = None
            state.logits = None
            state.hidden_states = None
            state.captured_features = None
            state.keepalive.clear()
        self._graphs.clear()
        self.graph_pool = self._initial_graph_pool
