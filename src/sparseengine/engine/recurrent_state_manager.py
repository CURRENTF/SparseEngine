from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch

import sparseengine.platforms as platforms
from sparseengine.config import Config
from sparseengine.distributed import ParallelContext
from sparseengine.engine.sequence import Sequence
from sparseengine.engine.speculative.verify_participant import VerifyParticipant
from sparseengine.kernels.triton.qwen3_5.gdn_verify_commit import (
    commit_gdn_conv_window,
    reconstruct_gdn_ssm_from_tuples,
)
from sparseengine.operators.gated_delta_rule import (
    GDN_PREFILL_CHECKPOINT_ALIGNMENT,
    GatedDeltaRulePrefillCheckpoints,
)
from sparseengine.platforms import device_runtime


@dataclass
class RecurrentPrefixPayload:
    token_count: int
    layer_states: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    pool_slot: int | None = None


@dataclass(frozen=True)
class PrefillCheckpointBatch:
    cu_starts: torch.Tensor
    conv_indices: torch.Tensor
    rows_by_boundary: dict[tuple[int, int], int]


@dataclass(frozen=True)
class RecurrentTensorSpec:
    """Exact TP-local geometry for one persistent recurrent tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype

    def __post_init__(self) -> None:
        name = str(self.name)
        shape = tuple(int(dim) for dim in self.shape)
        if not name or not shape or any(dim <= 0 for dim in shape):
            raise ValueError(
                f"Invalid recurrent tensor spec name={name!r} shape={shape!r}."
            )
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError(
                f"Recurrent tensor dtype must be torch.dtype, got {type(self.dtype).__name__}."
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "shape", shape)

    @property
    def nbytes(self) -> int:
        elements = 1
        for dim in self.shape:
            elements *= int(dim)
        return int(elements * torch.empty((), dtype=self.dtype).element_size())


@dataclass(frozen=True)
class RecurrentStateSpec:
    """Model-provided schema for one recurrent layer's persistent tensors."""

    name: str
    tensor_specs: tuple[RecurrentTensorSpec, ...]

    def __post_init__(self) -> None:
        tensor_specs = tuple(self.tensor_specs)
        names = tuple(spec.name for spec in tensor_specs)
        if not self.name or not names or any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError(
                f"Invalid recurrent state spec name={self.name!r} state_names={names!r}."
            )
        if any(not isinstance(spec, RecurrentTensorSpec) for spec in tensor_specs):
            raise TypeError("RecurrentStateSpec.tensor_specs must contain RecurrentTensorSpec values.")
        object.__setattr__(self, "tensor_specs", tensor_specs)

    @property
    def state_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.tensor_specs)

    @property
    def bytes_per_layer(self) -> int:
        return int(sum(spec.nbytes for spec in self.tensor_specs))

    def bytes_for_layers(self, num_layers: int) -> int:
        return int(self.bytes_per_layer * int(num_layers))


@dataclass(frozen=True)
class RecurrentCapacity:
    row_capacity: int
    total_rows: int
    bytes_per_row: int
    pool_bytes: int
    supported_active_sequences: int


class RecurrentStateManager(VerifyParticipant):
    """Preallocated per-sequence rows for a model-declared recurrent schema."""

    def __init__(
        self,
        config: Config,
        parallel_context: ParallelContext,
        *,
        device: torch.device,
        platform=None,
        state_spec: RecurrentStateSpec,
    ):
        self.config = config
        self.parallel_context = parallel_context
        self.rank = parallel_context.world_rank
        self.world_size = parallel_context.world_size
        self.tp_rank = parallel_context.attn_tp_rank
        self.tp_size = parallel_context.attn_tp_size
        self.ep_rank = parallel_context.moe_ep_rank
        self.ep_size = parallel_context.moe_ep_size
        self.device = torch.device(device)
        self.runtime_layout = config.runtime_layout
        self.state_spec = state_spec
        recurrent_layers = tuple(
            int(layer_idx)
            for layer_idx in self.runtime_layout.linear_attention_layer_indices
        )
        capacity = self.resolve_capacity(
            config,
            state_spec,
            num_recurrent_layers=len(recurrent_layers),
        )
        self.row_capacity = capacity.row_capacity
        self.bytes_per_row = capacity.bytes_per_row
        self.pool_bytes = capacity.pool_bytes
        if self.row_capacity <= 0:
            raise ValueError(f"Recurrent state row capacity must be positive, got {self.row_capacity}.")
        self.scratch_row = self.row_capacity
        self.seq_id_to_row: dict[int, int] = {}
        self.row_to_seq_id: list[int | None] = [None] * self.row_capacity
        self.free_rows: deque[int] = deque(range(self.row_capacity))
        allocator_peak_before = 0
        if platform is not None:
            allocator_peak_before = int(
                platform.get_allocator_stats(self.device).peak_allocated_bytes
            )
        self.layer_idx_to_local = {layer_idx: local for local, layer_idx in enumerate(recurrent_layers)}
        self.all_layer_buffers = {
            spec.name: torch.zeros(
                (len(recurrent_layers), capacity.total_rows, *spec.shape),
                dtype=spec.dtype,
                device=self.device,
            )
            for spec in state_spec.tensor_specs
        }
        self.layer_buffers = {
            layer_idx: {name: slab[local] for name, slab in self.all_layer_buffers.items()}
            for layer_idx, local in self.layer_idx_to_local.items()
        }
        allocator_peak_after = allocator_peak_before
        if platform is not None:
            allocator_peak_after = int(
                platform.get_allocator_stats(self.device).peak_allocated_bytes
            )
        self.prefill_checkpoint_interval = 0
        self.prefill_checkpoint_buffers: dict[str, torch.Tensor] = {}
        self.prefill_checkpoints: PrefillCheckpointBatch | None = None
        block_size = int(getattr(config, "prefix_cache_block_size", 0) or 0)
        conv_spec = state_spec.tensor_specs[0]
        if (
            getattr(config, "resolved_prefix_cache_mode", "disabled") == "radix"
            and state_spec.state_names == ("conv_state", "recurrent_state")
            and block_size >= GDN_PREFILL_CHECKPOINT_ALIGNMENT
            and block_size % GDN_PREFILL_CHECKPOINT_ALIGNMENT == 0
            and conv_spec.shape[-1] <= block_size
            and min(config.engine_prefill_chunk_size, config.max_num_batched_tokens) > block_size
        ):
            self.prefill_checkpoint_interval = block_size
            checkpoint_capacity = config.max_num_batched_tokens // block_size
            self.prefill_checkpoint_buffers = {
                name: slab.new_empty((slab.size(0), checkpoint_capacity, *slab.shape[2:]))
                for name, slab in self.all_layer_buffers.items()
            }
        self.decode_state_indices: dict[int, torch.Tensor] = {}
        self.pending_prefix_payloads: dict[
            int, tuple[RecurrentPrefixPayload, dict[int, object]]
        ] = {}
        self.prefix_snapshot_pool: dict[str, torch.Tensor] | None = None
        self.prefix_snapshot_capacity: int = 0
        self.prefix_snapshot_pool_bytes: int = 0
        self.free_prefix_snapshot_slots: deque[int] = deque()
        self._allocated_prefix_snapshot_slots: set[int] = set()
        config.recurrent_state_pool_bytes = int(self.pool_bytes)
        config.recurrent_state_bytes_per_row = int(self.bytes_per_row)
        config.recurrent_state_row_capacity = int(self.row_capacity)
        config.prefix_recurrent_bytes_per_block = int(self.bytes_per_row)
        config.recurrent_state_allocator_peak_before_bytes = int(
            allocator_peak_before
        )
        config.recurrent_state_allocator_peak_after_bytes = int(
            allocator_peak_after
        )

    def init_verify_buffers(self, layers, max_batch, max_width):
        self.verify_max_width = max_width
        self.verify_rows = torch.full((max_batch,), self.scratch_row, dtype=torch.int32, device=self.device)
        self.verify_cu = {}
        self.verify_batch = None
        conv = self.all_layer_buffers["conv_state"]
        _, _, value_heads, key_dim, value_dim = self.all_layer_buffers["recurrent_state"].shape
        key_heads = layers[next(iter(self.layer_idx_to_local))].linear_attn.num_k_heads
        prefix = (len(self.layer_idx_to_local), max_batch, max_width)
        self.verify_u = conv.new_empty((*prefix, value_heads, value_dim), dtype=torch.float32)
        self.verify_k = conv.new_empty((*prefix, key_heads, key_dim), dtype=torch.float32)
        self.verify_g = conv.new_empty((*prefix, value_heads), dtype=torch.float32)
        self.verify_raw_conv = conv.new_empty((*prefix, conv.shape[-2]))
        self.verify_conv_indices = torch.arange(max_batch, dtype=torch.int32, device=self.device)
        self.verify_has_initial = torch.ones(max_batch, dtype=torch.bool, device=self.device)
        pin_memory = self.device.type != "cpu" and platforms.current_platform.supports_pin_memory()
        self._verify_rows_host = torch.empty((max_batch,), dtype=torch.int32, device="cpu", pin_memory=pin_memory)
        self._verify_counts_host = torch.empty((max_batch,), dtype=torch.int32, device="cpu", pin_memory=pin_memory)
        self._verify_counts_gpu = torch.empty((max_batch,), dtype=torch.int32, device=self.device)

    def exact_verify_stage_bytes(self) -> int:
        if not hasattr(self, "verify_rows"):
            return 0
        tensors = (
            self.verify_u, self.verify_k, self.verify_g, self.verify_raw_conv,
            self.verify_rows, self.verify_conv_indices, self.verify_has_initial, *self.verify_cu.values(),
        )
        return sum(t.numel() * t.element_size() for t in tensors)

    def can_verify_batch(self, seqs, width):
        return (len(seqs) <= self.verify_rows.numel() and width <= self.verify_max_width
                and all(seq.seq_id in self.seq_id_to_row for seq in seqs))

    def begin_verify(self, seqs, *, verify_width, graph_batch_size, device):
        if self.verify_batch is not None or not self.can_verify_batch(seqs, verify_width):
            raise RuntimeError("Invalid recurrent verify batch or transaction already active.")
        if not len(seqs) <= graph_batch_size <= self.verify_rows.numel():
            raise ValueError("Recurrent graph batch exceeds staging capacity.")
        rows = [self.seq_id_to_row[seq.seq_id] for seq in seqs]
        for seq in seqs:
            if seq.seq_id in self.pending_prefix_payloads:
                for idx in self.layer_buffers:
                    self._materialize_pending_prefix_layer(seq.seq_id, idx)
        rows += [self.scratch_row] * (graph_batch_size - len(seqs))
        allocator = getattr(self, "_step_host_allocator", None)
        host = self._verify_rows_host if allocator is None else allocator.acquire_host_tensor(self._verify_rows_host)
        rows_np = host.numpy()
        rows_np[:graph_batch_size] = rows
        self.verify_rows[:graph_batch_size].copy_(
            host[:graph_batch_size],
            non_blocking=self._verify_rows_host.is_pinned(),
        )
        key = graph_batch_size, verify_width
        if key not in self.verify_cu:
            self.verify_cu[key] = torch.arange(graph_batch_size + 1, device=device, dtype=torch.long) * verify_width
        self.verify_batch = ([seq.seq_id for seq in seqs], verify_width)

    def get_verify_layer_buffers(self, idx, batch, width):
        local = self.layer_idx_to_local[idx]
        return (
            self.layer_buffers[idx], self.verify_rows[:batch], self.verify_cu[batch, width],
            self.verify_raw_conv[local, :batch, :width],
            (self.verify_u[local], self.verify_k[local], self.verify_g[local]),
        )

    def commit_verify(self, seqs, retained_counts, *, boundary_steps=None, snapshot_rows=None):
        if self.verify_batch is None:
            raise RuntimeError("No pending recurrent verify transaction.")
        ids, width = self.verify_batch
        if ids != [seq.seq_id for seq in seqs] or len(ids) != len(retained_counts):
            raise ValueError("Recurrent verify commit batch changed.")
        if isinstance(retained_counts, torch.Tensor) and retained_counts.is_cuda:
            if (retained_counts.device != self.verify_rows.device or retained_counts.dtype != torch.int32
                    or retained_counts.ndim != 1 or not retained_counts.is_contiguous()):
                raise ValueError("Device verify retained counts must be contiguous int32 [batch].")
            counts = retained_counts
        else:
            if not all(1 <= keep <= width for keep in retained_counts):
                raise ValueError("Invalid recurrent verify retained count.")
            batch = len(ids)
            counts_np = self._verify_counts_host.numpy()
            counts_np[:batch] = retained_counts
            counts = self._verify_counts_gpu[:batch]
            counts.copy_(self._verify_counts_host[:batch], non_blocking=self._verify_counts_host.is_pinned())
        rows = self.verify_rows[:len(ids)]
        if boundary_steps is not None:
            self._snapshot_verify_boundary(rows, boundary_steps, snapshot_rows, width)
        commit_gdn_conv_window(
            self.all_layer_buffers["conv_state"], self.verify_raw_conv, rows, rows, counts, width=width,
        )
        reconstruct_gdn_ssm_from_tuples(
            self.all_layer_buffers["recurrent_state"], rows, rows, counts,
            self.verify_u, self.verify_k, self.verify_g, width=width, steps_are_counts=True,
        )
        self.verify_batch = None

    @property
    def has_prefix_snapshot_pool(self) -> bool:
        return self.prefix_snapshot_pool is not None

    def init_prefix_snapshot_pool(self, capacity_blocks: int) -> None:
        capacity_blocks = int(capacity_blocks)
        if capacity_blocks <= 0:
            raise ValueError(
                f"Recurrent prefix snapshot pool capacity must be positive, got {capacity_blocks}."
            )
        if self.prefix_snapshot_pool is not None:
            if self._allocated_prefix_snapshot_slots:
                raise RuntimeError(
                    "Cannot reinitialize recurrent prefix snapshot pool while slots are allocated: "
                    f"allocated={len(self._allocated_prefix_snapshot_slots)}."
                )
            self.release_prefix_snapshot_pool()
        num_layers = len(self.layer_idx_to_local)
        # Contiguous [capacity, num_layers, *shape] slabs match the layer-strided
        # pointer layout expected by commit_gdn_conv_window / reconstruct_gdn_ssm_from_tuples
        # and eliminate runtime CUDA allocator fragmentation across prefix churn.
        self.prefix_snapshot_pool = {
            spec.name: torch.empty(
                (capacity_blocks, num_layers, *spec.shape),
                dtype=spec.dtype,
                device=self.device,
            )
            for spec in self.state_spec.tensor_specs
        }
        self.prefix_snapshot_capacity = capacity_blocks
        self.prefix_snapshot_pool_bytes = int(capacity_blocks * self.bytes_per_row)
        self.free_prefix_snapshot_slots = deque(range(capacity_blocks))
        self._allocated_prefix_snapshot_slots = set()

    def release_prefix_snapshot_pool(self, *, force: bool = False) -> None:
        if not force and self._allocated_prefix_snapshot_slots:
            raise RuntimeError(
                "Cannot release recurrent prefix snapshot pool while slots are allocated: "
                f"allocated={len(self._allocated_prefix_snapshot_slots)}."
            )
        self.prefix_snapshot_pool = None
        self.prefix_snapshot_capacity = 0
        self.prefix_snapshot_pool_bytes = 0
        self.free_prefix_snapshot_slots.clear()
        self._allocated_prefix_snapshot_slots.clear()

    def _acquire_prefix_snapshot_slot(self) -> tuple[int, dict[int, dict[str, torch.Tensor]]]:
        if self.prefix_snapshot_pool is None:
            raise RuntimeError("Recurrent prefix snapshot pool is not initialized.")
        if not self.free_prefix_snapshot_slots:
            raise RuntimeError(
                "Recurrent prefix snapshot pool exhausted: "
                f"capacity={self.prefix_snapshot_capacity} "
                f"allocated={len(self._allocated_prefix_snapshot_slots)}."
            )
        slot = int(self.free_prefix_snapshot_slots.popleft())
        self._allocated_prefix_snapshot_slots.add(slot)
        states = {
            idx: {name: pool[slot, local] for name, pool in self.prefix_snapshot_pool.items()}
            for idx, local in self.layer_idx_to_local.items()
        }
        return slot, states

    def allocate_prefix_snapshot_into(self, payload: RecurrentPrefixPayload) -> None:
        if payload.layer_states or payload.pool_slot is not None:
            raise RuntimeError("Recurrent prefix payload already owns device snapshot storage.")
        slot, states = self._acquire_prefix_snapshot_slot()
        payload.pool_slot = slot
        payload.layer_states = states

    def allocate_prefix_snapshot(self, token_count: int) -> RecurrentPrefixPayload:
        if self.prefix_snapshot_pool is not None:
            slot, states = self._acquire_prefix_snapshot_slot()
            return RecurrentPrefixPayload(token_count=int(token_count), layer_states=states, pool_slot=slot)
        # Standalone fallback when RecurrentStateManager is constructed without a coordinator pool.
        slabs = {name: pool.new_empty((pool.size(0), *pool.shape[2:]))
                 for name, pool in self.all_layer_buffers.items()}
        states = {
            idx: {name: slab[local] for name, slab in slabs.items()}
            for idx, local in self.layer_idx_to_local.items()
        }
        return RecurrentPrefixPayload(token_count, states)

    def _snapshot_verify_boundary(self, rows, boundary_steps, snapshot_rows, width):
        if len(boundary_steps) != rows.numel():
            raise ValueError("Recurrent boundary steps must match the verify batch.")
        first_layer = next(iter(self.layer_idx_to_local))
        conv_ptrs = []
        state_ptrs = []
        for step, payload in zip(boundary_steps, snapshot_rows, strict=True):
            if payload is None:
                if step >= 0:
                    raise ValueError("A recurrent boundary step requires a snapshot destination.")
                conv_ptrs.append(0)
                state_ptrs.append(0)
            else:
                if not 0 <= step < width:
                    raise ValueError("Recurrent boundary step exceeds the verify window.")
                states = payload.layer_states[first_layer]
                conv_ptrs.append(states["conv_state"].data_ptr())
                state_ptrs.append(states["recurrent_state"].data_ptr())
        steps = torch.tensor(boundary_steps, dtype=torch.int32, device="cpu").to(self.device, non_blocking=True)
        conv = torch.tensor(conv_ptrs, dtype=torch.long, device="cpu").to(self.device, non_blocking=True)
        state = torch.tensor(state_ptrs, dtype=torch.long, device="cpu").to(self.device, non_blocking=True)
        dst = self.verify_conv_indices[:rows.numel()]
        commit_gdn_conv_window(
            self.all_layer_buffers["conv_state"], self.verify_raw_conv, rows, dst, steps,
            width=width, dst_bases=conv, steps_are_counts=False,
        )
        reconstruct_gdn_ssm_from_tuples(
            self.all_layer_buffers["recurrent_state"], rows, dst, steps, self.verify_u, self.verify_k,
            self.verify_g, width=width, dst_bases=state,
        )

    def rollback_verify(self):
        self.verify_batch = None

    @staticmethod
    def resolve_capacity(
        config: Config,
        state_spec: RecurrentStateSpec,
        *,
        num_recurrent_layers: int,
    ) -> RecurrentCapacity:
        num_recurrent_layers = int(num_recurrent_layers)
        if num_recurrent_layers <= 0:
            raise ValueError(
                f"num_recurrent_layers must be positive, got {num_recurrent_layers}."
            )
        bytes_per_row = state_spec.bytes_for_layers(num_recurrent_layers)
        row_capacity = int(config.max_num_seqs_in_gpu)
        total_rows = row_capacity + 1
        pool_bytes = int(total_rows * bytes_per_row)
        budget_bytes = getattr(config, "recurrent_state_max_bytes", None)
        if budget_bytes is not None and pool_bytes > int(budget_bytes):
            raise RuntimeError(
                f"{state_spec.name} live recurrent-state pool exceeds recurrent_state_max_bytes: "
                f"required_bytes={pool_bytes} limit_bytes={int(budget_bytes)} "
                f"rows={total_rows} active_rows={row_capacity} "
                f"bytes_per_row={bytes_per_row}."
            )
        return RecurrentCapacity(
            row_capacity=int(row_capacity),
            total_rows=int(total_rows),
            bytes_per_row=int(bytes_per_row),
            pool_bytes=pool_bytes,
            supported_active_sequences=int(row_capacity),
        )

    def _allocate_row(self, seq_id: int) -> int:
        seq_id = int(seq_id)
        existing = self.seq_id_to_row.get(seq_id)
        if existing is not None:
            return int(existing)
        if not self.free_rows:
            raise RuntimeError(
                "Recurrent state row capacity exhausted: "
                f"capacity={self.row_capacity} active_sequences={len(self.seq_id_to_row)}."
            )
        row = int(self.free_rows.popleft())
        self.seq_id_to_row[seq_id] = row
        self.row_to_seq_id[row] = seq_id
        for buffers in self.layer_buffers.values():
            for buffer in buffers.values():
                buffer[row].zero_()
        return row

    def _ensure_buffer(self, layer_idx: int, name: str, value: torch.Tensor) -> torch.Tensor:
        layer_idx = int(layer_idx)
        name = str(name)
        buffers = self.layer_buffers.get(layer_idx)
        if buffers is None:
            raise RuntimeError(
                f"Recurrent state was requested for undeclared layer_idx={layer_idx}."
            )
        buffer = buffers.get(name)
        expected_shape = (self.row_capacity + 1, *value.shape)
        if buffer is None:
            raise RuntimeError(
                f"Recurrent state was requested for undeclared tensor name={name!r}."
            )
        if tuple(buffer.shape) != tuple(expected_shape):
            raise RuntimeError(
                "Recurrent state shape changed after row pool allocation: "
                f"layer_idx={layer_idx} name={name!r} "
                f"expected={tuple(buffer.shape[1:])} got={tuple(value.shape)}."
            )
        if buffer.dtype != value.dtype or buffer.device != value.device:
            raise RuntimeError(
                "Recurrent state dtype/device changed after row pool allocation: "
                f"layer_idx={layer_idx} name={name!r} "
                f"expected={buffer.dtype}/{buffer.device} got={value.dtype}/{value.device}."
            )
        return buffer

    def prepare_step(self, seqs: list[Sequence], is_prefill: bool) -> None:
        del is_prefill
        for seq in seqs:
            self._allocate_row(int(seq.seq_id))

    def prepare_prefill_checkpoints(self, seqs: list[Sequence]) -> None:
        self.prefill_checkpoints = None
        interval = self.prefill_checkpoint_interval
        cu_starts = [0]
        packed_start = 0
        rows_by_boundary = {}
        window = self.prefill_checkpoint_buffers["conv_state"].size(-1)
        conv_indices = []
        for seq in seqs:
            start = int(seq.num_prefilled_tokens)
            size = int(seq.current_chunk_size or 0)
            if start % interval and size > interval - start % interval:
                raise RuntimeError("GDN prefill with checkpoints must start on a prefix block boundary.")
            # Both providers emit each complete interval, including one at the
            # end of an aligned chunk. Radix uses the live row for that endpoint.
            for offset in range(interval, size + 1, interval):
                if offset < size:
                    rows_by_boundary[int(seq.seq_id), start + offset] = len(conv_indices)
                end = packed_start + offset
                conv_indices.append(list(range(end - window, end)))
            cu_starts.append(len(conv_indices))
            packed_start += size
        if rows_by_boundary:
            if len(conv_indices) > self.prefill_checkpoint_buffers["conv_state"].size(1):
                raise RuntimeError("GDN prefill checkpoint count exceeds the configured token budget.")
            self.prefill_checkpoints = PrefillCheckpointBatch(
                cu_starts=torch.tensor(cu_starts, dtype=torch.int64, device="cpu").to(self.device, non_blocking=True),
                conv_indices=torch.tensor(conv_indices, dtype=torch.int64, device="cpu").to(self.device, non_blocking=True),
                rows_by_boundary=rows_by_boundary,
            )

    def prefill_layer_checkpoints(
        self, layer_idx: int, projected_qkv: torch.Tensor,
    ) -> GatedDeltaRulePrefillCheckpoints | None:
        batch = self.prefill_checkpoints
        if batch is None:
            return None
        local = self.layer_idx_to_local[layer_idx]
        count = batch.conv_indices.size(0)
        buffers = self.prefill_checkpoint_buffers
        buffers["conv_state"][local, :count].copy_(projected_qkv[batch.conv_indices].transpose(-1, -2))
        return GatedDeltaRulePrefillCheckpoints(
            states=buffers["recurrent_state"][local, :count],
            cu_starts=batch.cu_starts,
            interval=self.prefill_checkpoint_interval,
        )

    def build_prefill_recurrent_payload(self, seq: Sequence, token_count: int) -> RecurrentPrefixPayload:
        if token_count == int(seq.num_prefilled_tokens) + int(seq.current_chunk_size):
            return self.build_prefix_recurrent_payload(seq, token_count)
        batch = self.prefill_checkpoints
        row = None if batch is None else batch.rows_by_boundary.get((int(seq.seq_id), token_count))
        if row is None:
            raise RuntimeError(f"Missing GDN prefill checkpoint for seq_id={seq.seq_id} at token {token_count}.")
        payload = self.allocate_prefix_snapshot(token_count)
        try:
            if payload.pool_slot is not None:
                for name, pool in self.prefix_snapshot_pool.items():
                    pool[payload.pool_slot].copy_(self.prefill_checkpoint_buffers[name][:, row])
            else:
                for layer_idx, states in payload.layer_states.items():
                    local = self.layer_idx_to_local[layer_idx]
                    for name, state in states.items():
                        state.copy_(self.prefill_checkpoint_buffers[name][local, row])
        except BaseException:
            self.free_prefix_recurrent_payload(payload)
            raise
        return payload

    def prepare_decode_static(
        self,
        seqs: list[Sequence],
        *,
        token_batch: int,
        device: torch.device,
    ) -> None:
        self.prepare_step(seqs, is_prefill=False)
        token_batch = int(token_batch)
        if token_batch < len(seqs):
            raise RuntimeError(
                f"{self.state_spec.name} static decode has fewer token rows than real sequences: "
                f"token_batch={token_batch} real_batch={len(seqs)}."
            )
        rows = [self.seq_id_to_row[int(seq.seq_id)] for seq in seqs]
        rows.extend([self.scratch_row] * (token_batch - len(seqs)))
        state_indices = self.decode_state_indices.get(token_batch)
        if state_indices is None:
            state_indices = torch.empty(token_batch, dtype=torch.int32, device=device)
            self.decode_state_indices[token_batch] = state_indices
        elif state_indices.device != device:
            raise RuntimeError(
                f"{self.state_spec.name} decode state-index buffer changed device: "
                f"expected={state_indices.device} got={device}."
            )
        state_indices.copy_(torch.tensor(rows, dtype=torch.int32, device=device))

    def on_forward_end(self, seqs: list[Sequence], is_prefill: bool) -> None:
        del seqs, is_prefill

    def free_seq(self, seq_id: int) -> None:
        seq_id = int(seq_id)
        self.pending_prefix_payloads.pop(seq_id, None)
        row = self.seq_id_to_row.pop(seq_id, None)
        if row is None:
            return
        if self.row_to_seq_id[row] != seq_id:
            raise RuntimeError(
                "Recurrent state row ownership is inconsistent: "
                f"seq_id={seq_id} row={row} owner={self.row_to_seq_id[row]}."
            )
        self.row_to_seq_id[row] = None
        self.free_rows.append(int(row))

    def reset_after_warmup(self) -> None:
        if self._allocated_prefix_snapshot_slots:
            raise RuntimeError(
                "Recurrent prefix snapshot slots leaked across warmup reset: "
                f"allocated={len(self._allocated_prefix_snapshot_slots)}."
            )
        self.prefill_checkpoints = None
        self.pending_prefix_payloads.clear()
        self.seq_id_to_row.clear()
        self.row_to_seq_id = [None] * self.row_capacity
        self.free_rows = deque(range(self.row_capacity))
        for buffers in self.layer_buffers.values():
            for buffer in buffers.values():
                buffer.zero_()

    def get_layer_state(self, seq_id: int, layer_idx: int) -> dict[str, torch.Tensor] | None:
        self._materialize_pending_prefix_layer(int(seq_id), int(layer_idx))
        row = self.seq_id_to_row.get(int(seq_id))
        buffers = self.layer_buffers.get(int(layer_idx))
        if row is None or not buffers:
            return None
        return {name: buffer[row] for name, buffer in buffers.items()}

    def set_layer_state(
        self,
        seq_id: int,
        layer_idx: int,
        states: dict[str, torch.Tensor],
    ) -> None:
        layer_idx = int(layer_idx)
        if self.runtime_layout is not None and not self.runtime_layout.is_linear_attention(layer_idx):
            raise RuntimeError(f"layer_idx={layer_idx} is full_attention and has no recurrent state")
        missing = [name for name in self.state_spec.state_names if name not in states]
        unexpected = [name for name in states if name not in self.state_spec.state_names]
        if missing or unexpected:
            raise RuntimeError(
                f"{self.state_spec.name} recurrent state schema mismatch: "
                f"missing={missing} unexpected={unexpected}."
            )
        for name, value in states.items():
            if not torch.is_tensor(value):
                raise TypeError(
                    f"Recurrent state {name!r} must be a tensor, got {type(value).__name__}."
                )
        row = self._allocate_row(int(seq_id))
        for name, value in states.items():
            buffer = self._ensure_buffer(layer_idx, str(name), value)
            buffer[row].copy_(value.detach())

    def get_decode_layer_state(
        self,
        seqs: list[Sequence],
        *,
        layer_idx: int,
        token_batch: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        layer_idx = int(layer_idx)
        token_batch = int(token_batch)
        real_batch = len(seqs)
        for seq in seqs:
            self._materialize_pending_prefix_layer(int(seq.seq_id), layer_idx)
        if token_batch < real_batch:
            raise RuntimeError(
                f"{self.state_spec.name} decode has fewer token rows than real sequences: "
                f"token_batch={token_batch} real_batch={real_batch}."
            )
        buffers = self.layer_buffers.get(layer_idx)
        missing = [name for name in self.state_spec.state_names if not buffers or name not in buffers]
        if missing:
            raise RuntimeError(
                f"{self.state_spec.name} decode requires initialized recurrent state for "
                f"layer_idx={layer_idx}; missing={missing}."
            )
        state_buffers = {name: buffers[name] for name in self.state_spec.state_names}
        tensor_specs = {
            tensor_spec.name: tensor_spec
            for tensor_spec in self.state_spec.tensor_specs
        }
        for name, buffer in state_buffers.items():
            expected_dtype = tensor_specs[name].dtype
            if buffer.dtype != expected_dtype or buffer.device != device:
                raise RuntimeError(
                    f"{self.state_spec.name} decode recurrent pool does not match its model schema: "
                    f"layer_idx={layer_idx} name={name} pool={buffer.dtype}/{buffer.device} "
                    f"expected={expected_dtype}/{device}."
                )
        activation_state_name = (
            "conv_state"
            if "conv_state" in tensor_specs
            else (
                self.state_spec.state_names[0]
                if len({spec.dtype for spec in self.state_spec.tensor_specs}) == 1
                else None
            )
        )
        if (
            activation_state_name is not None
            and tensor_specs[activation_state_name].dtype != dtype
        ):
            raise RuntimeError(
                f"{self.state_spec.name} decode activation dtype does not match "
                f"{activation_state_name}: activation={dtype} "
                f"state={tensor_specs[activation_state_name].dtype}."
            )
        expected_rows: list[int] = []
        for seq in seqs:
            row = self.seq_id_to_row.get(int(seq.seq_id))
            if row is None:
                raise RuntimeError(
                    f"{self.state_spec.name} decode requires recurrent state for every sequence: "
                    f"missing_seq_id={seq.seq_id}."
                )
            expected_rows.append(int(row))
        for buffer in state_buffers.values():
            buffer[self.scratch_row].zero_()
        state_indices = self.decode_state_indices.get(token_batch)
        if state_indices is None:
            raise RuntimeError(
                f"{self.state_spec.name} decode state-index buffer was not prepared for the static batch: "
                f"token_batch={token_batch}."
            )
        expected_rows.extend([self.scratch_row] * (token_batch - real_batch))
        if state_indices.device.type == "cpu" and state_indices.tolist() != expected_rows:
            raise RuntimeError(
                f"{self.state_spec.name} decode state-index buffer is stale: "
                f"expected={expected_rows} got={state_indices.tolist()}."
            )
        return state_buffers, state_indices

    def build_prefix_recurrent_payload(self, seq: Sequence, token_count: int) -> RecurrentPrefixPayload:
        token_count = int(token_count)
        if token_count <= 0:
            raise ValueError(f"token_count must be > 0, got {token_count}.")
        block_size = int(getattr(self.config, "prefix_cache_block_size", 0) or 0)
        if block_size > 0 and token_count % block_size != 0:
            raise ValueError(
                "Recurrent prefix snapshots are only valid at prefix block boundaries: "
                f"seq_id={seq.seq_id} token_count={token_count} block_size={block_size}."
            )
        row = self.seq_id_to_row.get(int(seq.seq_id))
        if row is None:
            raise RuntimeError(f"Cannot snapshot recurrent state for unknown seq_id={seq.seq_id}.")
        if self.prefix_snapshot_pool is not None:
            slot, payload_states = self._acquire_prefix_snapshot_slot()
            for name, pool in self.prefix_snapshot_pool.items():
                pool[slot].copy_(self.all_layer_buffers[name][:, row])
            return RecurrentPrefixPayload(
                token_count=token_count,
                layer_states=payload_states,
                pool_slot=slot,
            )
        payload_states: dict[int, dict[str, torch.Tensor]] = {}
        for layer_idx, buffers in self.layer_buffers.items():
            if self.runtime_layout is not None and not self.runtime_layout.is_linear_attention(layer_idx):
                continue
            payload_states[layer_idx] = {
                name: buffer[row].detach().clone()
                for name, buffer in buffers.items()
            }
        return RecurrentPrefixPayload(token_count=token_count, layer_states=payload_states)

    def attach_prefix_recurrent_payload(
        self,
        seq: Sequence,
        payload: RecurrentPrefixPayload | None,
        *,
        readiness_events: dict[int, object] | None = None,
    ) -> None:
        if payload is None:
            return
        if int(payload.token_count) <= 0:
            raise RuntimeError(f"Invalid recurrent prefix payload token_count={payload.token_count}.")
        block_size = int(getattr(self.config, "prefix_cache_block_size", 0) or 0)
        if block_size > 0 and int(payload.token_count) % block_size != 0:
            raise RuntimeError(
                "Cannot attach recurrent prefix payload from a non-boundary snapshot: "
                f"seq_id={seq.seq_id} token_count={payload.token_count} block_size={block_size}."
            )
        if readiness_events is not None:
            expected_layers = set(int(layer_idx) for layer_idx in payload.layer_states)
            if set(int(layer_idx) for layer_idx in readiness_events) != expected_layers:
                raise RuntimeError(
                    "Recurrent prefix readiness events do not match payload layers: "
                    f"expected={sorted(expected_layers)} got={sorted(readiness_events)}."
                )
            self._allocate_row(int(seq.seq_id))
            self.pending_prefix_payloads[int(seq.seq_id)] = (
                payload,
                {int(layer_idx): event for layer_idx, event in readiness_events.items()},
            )
            return
        if payload.pool_slot is not None and self.prefix_snapshot_pool is not None:
            slot = int(payload.pool_slot)
            if slot not in self._allocated_prefix_snapshot_slots:
                raise RuntimeError(
                    f"Cannot attach unallocated recurrent prefix snapshot slot={slot}."
                )
            row = self._allocate_row(int(seq.seq_id))
            for name, pool in self.prefix_snapshot_pool.items():
                self.all_layer_buffers[name][:, row].copy_(pool[slot])
            return
        for layer_idx, state in payload.layer_states.items():
            self.set_layer_state(int(seq.seq_id), int(layer_idx), state)

    def _materialize_pending_prefix_layer(self, seq_id: int, layer_idx: int) -> None:
        pending = self.pending_prefix_payloads.get(int(seq_id))
        if pending is None:
            return
        payload, readiness_events = pending
        state = payload.layer_states.get(int(layer_idx))
        if state is None:
            return
        event = readiness_events.pop(int(layer_idx), None)
        if event is None:
            raise RuntimeError(
                f"Recurrent prefix layer={layer_idx} is missing its H2D readiness event."
            )
        if device_runtime.is_stream_capturing():
            raise RuntimeError(
                "Recurrent prefix H2D readiness waits are forbidden during graph capture."
            )
        device_runtime.wait_event(event, device=self.device)
        self.set_layer_state(int(seq_id), int(layer_idx), state)
        if not readiness_events:
            self.pending_prefix_payloads.pop(int(seq_id), None)

    def free_prefix_recurrent_payload(self, payload: RecurrentPrefixPayload | None) -> None:
        if payload is None:
            return
        slot = payload.pool_slot
        if slot is not None:
            if self.prefix_snapshot_pool is None or slot not in self._allocated_prefix_snapshot_slots:
                raise RuntimeError(
                    f"Cannot free unallocated recurrent prefix snapshot slot={slot}."
                )
            self._allocated_prefix_snapshot_slots.remove(slot)
            self.free_prefix_snapshot_slots.append(int(slot))
            payload.pool_slot = None
        payload.layer_states = {}

    def prefix_recurrent_snapshot_nbytes(self) -> int:
        return int(self.bytes_per_row)

    def prefix_recurrent_payload_nbytes(self, payload: RecurrentPrefixPayload | None) -> int:
        if payload is None:
            return 0
        total = 0
        for state in payload.layer_states.values():
            for tensor in state.values():
                if torch.is_tensor(tensor):
                    total += int(tensor.numel() * tensor.element_size())
        return int(total)
