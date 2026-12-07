"""Draft KV storage coupled to target slots or a bounded per-request ring."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

import sparseengine.platforms as platforms
from sparseengine.engine.sequence import Sequence
from sparseengine.method_registry import DraftKVBindingMode


@dataclass(frozen=True)
class DraftKVSpec:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    is_mla: bool = False
    mla_dim: int = 0
    block_size: int = 16
    sliding_window: int | None = None
    carry_hidden_size: int = 0

    @property
    def bytes_per_slot(self) -> int:
        elements = self.mla_dim if self.is_mla else 2 * self.num_kv_heads * self.head_dim
        return self.num_layers * elements * self.dtype.itemsize


@dataclass(frozen=True)
class DraftAttentionView:
    k_cache: torch.Tensor
    v_cache: torch.Tensor | None
    page_table: torch.Tensor
    kv_seqlens: torch.Tensor
    write_slots: torch.Tensor
    cu_seqlens_q: torch.Tensor | None = None


class DraftKVStore(Protocol):
    spec: DraftKVSpec
    binding_mode: DraftKVBindingMode
    window_size: int | None
    draft_context_capacity: int

    def exact_reserved_bytes(self) -> int: ...
    def extra_bytes_per_target_slot(self) -> int: ...
    def bind_to_cache_manager(self, cache_manager) -> None: ...
    def release_cache_binding(self) -> None: ...
    def can_verify_batch(self, seqs: list[Sequence], verify_width: int) -> bool: ...
    def has_context(self, seq_id: int) -> bool: ...
    def context_len(self, seq_id: int) -> int: ...
    def free_seq(self, seq_id: int) -> None: ...
    def reset_after_warmup(self) -> None: ...

    def prepare_draft_attention_view(
        self, seqs: list[Sequence], block_size: int
    ) -> DraftAttentionView: ...

    def prepare_draft_attention_view_into(
        self, seqs, block_size, *, metadata_buf, page_table_buf, kv_seqlens_buf, write_slots_buf, cu_seqlens_q,
    ) -> DraftAttentionView: ...

    def prepare_verify_write_slots(self, seqs, retained_counts, width): ...

    def write_span(
        self, seq_id: int, start: int, positions: torch.Tensor,
        k_layers: list[torch.Tensor], v_layers: list[torch.Tensor] | None,
        target_slots: torch.Tensor | None, *, missing_first: bool = False,
    ) -> None: ...

    def write_prefill_kv(
        self, seqs: list[Sequence], k_layers: list[torch.Tensor], v_layers: list[torch.Tensor] | None,
        cu_seqlens_q: torch.Tensor, positions: torch.Tensor, target_slot_mapping: torch.Tensor | None,
    ) -> None: ...

    def write_verify_committed_kv(
        self, seqs: list[Sequence], k_layers: list[torch.Tensor], v_layers: list[torch.Tensor] | None,
        retained_counts: list[int], positions: torch.Tensor, committed_target_slots: list[torch.Tensor] | None,
    ) -> None: ...

    def previous_hidden(self, seq_id: int, position: int) -> torch.Tensor | None: ...
    def set_previous_hidden(self, seq_id: int, position: int, hidden: torch.Tensor) -> None: ...


class _DraftKVStore(DraftKVStore):
    binding_mode: DraftKVBindingMode
    window_size: int | None = None

    def __init__(self, spec: DraftKVSpec, max_batch_size: int):
        self.spec = spec
        self.max_batch_size = max_batch_size

    def bind_to_cache_manager(self, cache_manager):
        self.manager = cache_manager
        self.device = cache_manager.device
        slots = self.fixed_slots
        if self.extra_bytes_per_target_slot():
            slots += cache_manager.config.num_kvcache_slots
        dims = (self.spec.mla_dim,) if self.spec.is_mla else (self.spec.num_kv_heads, self.spec.head_dim)
        self.k_cache = torch.empty(
            (self.spec.num_layers, slots, *dims), dtype=self.spec.dtype, device=self.device
        )
        self.v_cache = None if self.spec.is_mla else torch.empty_like(self.k_cache)
        if self.spec.carry_hidden_size:
            # A prefix hit can omit the predecessor hidden for the first newly computed token.
            self.valid = torch.zeros(slots, dtype=torch.bool, device=self.device)
            self.carry_hidden = self.k_cache.new_empty((self.max_batch_size, self.spec.carry_hidden_size))
            self._reset_carry()
        pin_memory = self.device.type != "cpu" and platforms.current_platform.supports_pin_memory()
        self._commit_meta_host = torch.empty((self.max_batch_size, 4), dtype=torch.int32, device="cpu", pin_memory=pin_memory)
        self._commit_meta_gpu = torch.empty((self.max_batch_size, 4), dtype=torch.int32, device=self.device)

    def release_cache_binding(self):
        self.manager = None
        self.k_cache = self.v_cache = None
        self._commit_meta_host = self._commit_meta_gpu = None
        if self.spec.carry_hidden_size:
            self.valid = self.carry_hidden = None

    @property
    def slot_bytes(self):
        return self.spec.bytes_per_slot + int(bool(self.spec.carry_hidden_size))

    def exact_reserved_bytes(self):
        carry_bytes = self.max_batch_size * self.spec.carry_hidden_size * self.spec.dtype.itemsize
        return self.fixed_slots * self.slot_bytes + carry_bytes

    def _reset_carry(self):
        self.carry_rows = {}
        self.carry_free = list(reversed(range(self.max_batch_size)))

    def previous_hidden(self, seq_id, position):
        entry = self.carry_rows.get(seq_id)
        return self.carry_hidden[entry[0]] if entry is not None and entry[1] == position else None

    def set_previous_hidden(self, seq_id, position, hidden):
        entry = self.carry_rows.get(seq_id)
        if entry is None and not self.carry_free:
            return
        row = entry[0] if entry is not None else self.carry_free.pop()
        self.carry_hidden[row].copy_(hidden)
        self.carry_rows[seq_id] = (row, position)

    def free_seq(self, seq_id):
        if self.spec.carry_hidden_size:
            entry = self.carry_rows.pop(seq_id, None)
            if entry is not None:
                self.carry_free.append(entry[0])

    def reset_after_warmup(self):
        if self.spec.carry_hidden_size:
            self._reset_carry()

    def extra_bytes_per_target_slot(self):
        return 0

    def write_span(self, seq_id, start, positions, k_layers, v_layers, target_slots, *, missing_first=False):
        """Publish one contiguous logical span. Only accepted inputs enter this path."""
        slots = self._write_slots(seq_id, start, positions, target_slots)
        if slots is None:
            return
        size = slots.numel()
        if size:
            if self.spec.carry_hidden_size:
                self.valid.index_fill_(0, slots, True)
                if missing_first and size == positions.numel():
                    self.valid.index_fill_(0, slots[:1], False)
            for i, keys in enumerate(k_layers):
                self.k_cache[i].index_copy_(0, slots, keys[-size:])
                if v_layers is not None:
                    self.v_cache[i].index_copy_(0, slots, v_layers[i][-size:])

    def write_prefill_kv(self, seqs, k_layers, v_layers, cu_seqlens_q, positions, target_slot_mapping):
        offsets = cu_seqlens_q.tolist()
        for seq, lo, hi in zip(seqs, offsets, offsets[1:]):
            self.write_span(
                seq.seq_id, seq.num_prefilled_tokens, positions[lo:hi],
                [k[lo:hi] for k in k_layers], [v[lo:hi] for v in v_layers] if v_layers else None,
                target_slot_mapping[lo:hi] if target_slot_mapping is not None else None,
            )

    def write_verify_committed_kv(self, seqs, k_layers, v_layers, retained_counts, positions, committed_target_slots):
        offset = 0
        for i, (seq, count) in enumerate(zip(seqs, retained_counts, strict=True)):
            part = slice(offset, offset + count)
            self.write_span(
                seq.seq_id, seq.decode_input_position, positions[part],
                [k[part] for k in k_layers], [v[part] for v in v_layers] if v_layers else None,
                committed_target_slots[i] if committed_target_slots is not None else None,
            )
            offset += count

    def prepare_draft_attention_view(self, seqs, block_size):
        if not 0 < len(seqs) <= self.max_batch_size or not 0 < block_size <= self.spec.block_size:
            raise ValueError("Draft batch or block exceeds the reserved scratch capacity.")
        ids = [seq.seq_id for seq in seqs]
        lengths = [self.context_len(sid) for sid in ids]
        lens = torch.tensor(lengths, device=self.device, dtype=torch.int32)
        cols = torch.arange(max(lengths) + block_size, device=self.device, dtype=torch.int32)
        context, scratch = self._read_slots(ids, lens, cols, block_size)
        table = torch.where(cols < lens[:, None], context, scratch)
        write = table.gather(1, lens[:, None].long() + torch.arange(block_size, device=self.device))
        if self.spec.carry_hidden_size:
            # Missing predecessor states leave holes in MTP's shifted latents.
            # Compact IDs in logical order, then append writable draft positions.
            valid = (cols < lens[:, None]) & self.valid[table.long()]
            prefix = valid.cumsum(1)
            counts = prefix[:, -1].contiguous()
            dest = torch.where(valid, prefix - 1, counts[:, None] + cols - prefix)
            table = torch.empty_like(table).scatter_(1, dest, table)
            table.scatter_(1, counts[:, None] + torch.arange(block_size, device=self.device),
                           write.to(table.dtype))
            lens = counts.int()
        cu_q = None
        if self.device.type == "cuda" and not self.spec.is_mla:
            cu_q = torch.arange(0, (len(seqs) + 1) * block_size, block_size, dtype=torch.int32, device=self.device)
        return DraftAttentionView(
            self.k_cache, self.v_cache, table.int(), lens + block_size, write.flatten().long(), cu_q,
        )

    def prepare_draft_attention_view_into(
        self, seqs, block_size, *, metadata_buf, page_table_buf, kv_seqlens_buf, write_slots_buf, cu_seqlens_q,
        host_metadata_buf=None,
    ):
        from sparseengine.kernels.triton.speculative.dflash_ops import fill_draft_page_table

        batch, width = page_table_buf.shape
        if not len(seqs) <= batch <= self.max_batch_size or not 0 < block_size <= self.spec.block_size:
            raise ValueError("Draft graph batch or block exceeds the reserved scratch capacity.")
        rows = self._draft_view_rows(seqs)
        if any(length + block_size > width for _, length, _ in rows):
            raise ValueError("Draft graph page table does not cover the committed context.")
        if host_metadata_buf is not None:
            meta_np = host_metadata_buf.numpy()
            for idx, entry in enumerate(rows):
                meta_np[idx] = entry
            if len(rows) < batch:
                meta_np[len(rows):] = (-1, 0, 0)
            metadata_buf.copy_(host_metadata_buf, non_blocking=host_metadata_buf.is_pinned())
        else:
            rows.extend([(-1, 0, 0)] * (batch - len(rows)))
            metadata_buf.copy_(torch.tensor(rows, dtype=torch.int32, device="cpu"), non_blocking=True)
        fill_draft_page_table(
            metadata_buf, self._draft_target_table(), page_table_buf, kv_seqlens_buf, write_slots_buf,
            block_size=block_size, scratch_base=self._draft_scratch_base(),
            scratch_stride=self.spec.block_size, ring_capacity=self._draft_ring_capacity(),
        )
        return DraftAttentionView(
            self.k_cache, self.v_cache, page_table_buf, kv_seqlens_buf, write_slots_buf, cu_seqlens_q,
        )

    def prepare_verify_write_slots(self, seqs, retained_counts, width):
        from sparseengine.kernels.triton.speculative.draft_kv_write import prepare_draft_commit_slots

        rows = self._draft_commit_rows(seqs, retained_counts)
        count = len(rows)
        host = getattr(self, "_commit_meta_host", None)
        if host is not None and count <= host.size(0):
            meta_np = host.numpy()
            for idx, entry in enumerate(rows):
                meta_np[idx] = entry
            metadata = self._commit_meta_gpu[:count]
            metadata.copy_(host[:count], non_blocking=host.is_pinned())
        else:
            metadata = torch.tensor(rows, dtype=torch.int32, device="cpu").to(self.device, non_blocking=True)
        return prepare_draft_commit_slots(
            metadata, self._draft_target_table(), width,
            ring_capacity=self._draft_ring_capacity(), window=self.window_size or 0,
        )

    def can_verify_batch(self, seqs, verify_width):
        return len(seqs) <= self.max_batch_size


class SharedSlotDraftKVStore(_DraftKVStore):
    binding_mode = DraftKVBindingMode.SHARED_SLOTS

    @property
    def fixed_slots(self):
        return self.max_batch_size * self.spec.block_size

    def extra_bytes_per_target_slot(self):
        return self.slot_bytes

    def _write_slots(self, seq_id, start, positions, target_slots):
        if target_slots is None or target_slots.numel() != positions.numel():
            raise ValueError("Shared-slot draft writes require one target slot per token.")
        return target_slots.long()

    def has_context(self, seq_id):
        return self.context_len(seq_id) > 0

    def context_len(self, seq_id):
        row = self.manager.seq_id_to_row.get(seq_id)
        return int(self.manager.row_seq_lens[row]) if row is not None else 0

    def _read_slots(self, ids, lens, cols, width):
        rows = torch.tensor([self.manager.seq_id_to_row[sid] for sid in ids], device=self.device)
        target = self.manager.buffer_req_to_token_slots
        context = target[rows[:, None], cols.clamp_max(target.shape[1] - 1).long()]
        base = self.manager.config.num_kvcache_slots
        scratch = base + torch.arange(len(ids), device=self.device) * self.spec.block_size
        return context, scratch[:, None] + (cols - lens[:, None]).clamp(0, width - 1)

    @property
    def draft_context_capacity(self):
        return self.manager.buffer_req_to_token_slots.shape[1]

    def _draft_target_table(self):
        return self.manager.buffer_req_to_token_slots

    def _draft_scratch_base(self):
        return self.manager.config.num_kvcache_slots

    def _draft_ring_capacity(self):
        return 0

    def _draft_view_rows(self, seqs):
        rows = [self.manager.seq_id_to_row[seq.seq_id] for seq in seqs]
        return [(row, int(self.manager.row_seq_lens[row]), 0) for row in rows]

    def _draft_commit_rows(self, seqs, retained_counts):
        rows = [self.manager.seq_id_to_row[seq.seq_id] for seq in seqs]
        return [
            (row, seq.decode_input_position, int(self.manager.row_seq_lens[row]) - keep, keep)
            for row, seq, keep in zip(rows, seqs, retained_counts, strict=True)
        ]


class RingDraftKVStore(_DraftKVStore):
    binding_mode = DraftKVBindingMode.BOUNDED_RING

    def __init__(self, spec, max_batch_size, window_size):
        super().__init__(spec, max_batch_size)
        if window_size <= 0:
            raise ValueError("Draft ring window must be positive.")
        self.window_size = window_size
        self.ring_cap = (window_size + spec.block_size + 63) // 64 * 64
        self.reset_after_warmup()

    @property
    def fixed_slots(self):
        padding_slots = 0 if self.spec.is_mla else self.max_batch_size * self.spec.block_size
        return self._draft_scratch_base() + padding_slots

    def reset_after_warmup(self):
        super().reset_after_warmup()
        self.rows = {}
        self.spans = {}
        self.free_rows = list(reversed(range(self.max_batch_size)))

    def free_seq(self, seq_id):
        super().free_seq(seq_id)
        row = self.rows.pop(seq_id, None)
        if row is not None:
            self.free_rows.append(row)
            del self.spans[seq_id]

    def can_verify_batch(self, seqs, verify_width):
        return super().can_verify_batch(seqs, verify_width) and sum(
            seq.seq_id not in self.rows for seq in seqs
        ) <= len(self.free_rows)

    def _write_slots(self, seq_id, start, positions, target_slots):
        if not positions.numel():
            return None
        row = self._reserve_span(seq_id, start, positions.numel())
        if row is None:
            return None
        return 1 + row * self.ring_cap + positions[-self.window_size:].remainder(self.ring_cap)

    def _reserve_span(self, seq_id, start, count):
        if seq_id not in self.rows:
            if not self.free_rows:
                return None  # This request continues ordinary target decoding.
            self.rows[seq_id] = self.free_rows.pop()
        floor, previous_end = self.spans.get(seq_id, (start, start))
        end = start + count
        floor = max(floor if previous_end == start else start, end - self.window_size)
        self.spans[seq_id] = floor, end
        return self.rows[seq_id]

    def has_context(self, seq_id):
        return seq_id in self.spans

    def context_len(self, seq_id):
        floor, end = self.spans.get(seq_id, (0, 0))
        return end - floor

    def _read_slots(self, ids, lens, cols, width):
        rows = torch.tensor([self.rows[sid] for sid in ids], device=self.device)
        starts = torch.tensor([self.spans[sid][0] for sid in ids], device=self.device)
        slots = 1 + rows[:, None] * self.ring_cap + (starts[:, None] + cols).remainder(self.ring_cap)
        return slots, slots

    @property
    def draft_context_capacity(self):
        return self.window_size

    def _draft_target_table(self):
        return None

    def _draft_scratch_base(self):
        return 1 + self.max_batch_size * self.ring_cap

    def _draft_ring_capacity(self):
        return self.ring_cap

    def _draft_view_rows(self, seqs):
        result = []
        for seq in seqs:
            start, end = self.spans[seq.seq_id]
            result.append((self.rows[seq.seq_id], end - start, start))
        return result

    def _draft_commit_rows(self, seqs, retained_counts):
        result = []
        for seq, keep in zip(seqs, retained_counts, strict=True):
            start = seq.decode_input_position
            row = self._reserve_span(seq.seq_id, start, keep)
            result.append((-1 if row is None else row, start, 0, keep))
        return result


def create_draft_kv_store(config, spec: DraftKVSpec) -> DraftKVStore:
    mode = config.resolved_speculative_verify_contract.default_draft_kv_binding
    if mode is DraftKVBindingMode.SHARED_SLOTS:
        return SharedSlotDraftKVStore(spec, config.speculative_max_batch_size)
    if mode is DraftKVBindingMode.BOUNDED_RING:
        window = config.speculative_draft_window_size or spec.sliding_window or min(2048, config.max_model_len)
        if spec.sliding_window is not None:
            window = min(window, spec.sliding_window)
        return RingDraftKVStore(spec, config.speculative_max_batch_size, window)
    raise ValueError(f"Cannot allocate draft KV for binding {mode}.")
