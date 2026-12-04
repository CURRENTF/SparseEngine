# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


# Adapted from SGLang (python/sglang/kernels/ops/speculative/dspark/fused_kv_write.py, Apache-2.0).
@triton.jit
def _fused_kv_norm_rope_write(
    kv, norm_weight, inv_freq, positions, slots, counts, k_cache, v_cache,
    WIDTH: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr, LAYERS: tl.constexpr,
    SLOTS: tl.constexpr, EPS: tl.constexpr, ROPE_SCALE: tl.constexpr,
    HEAD_BLOCK: tl.constexpr, DIM_BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    if token % WIDTH >= tl.load(counts + token // WIDTH):
        return
    dest = tl.load(slots + token).to(tl.int64)
    if dest < 0:
        return
    pos = tl.load(positions + token).to(tl.float32)
    head = tl.arange(0, HEAD_BLOCK)
    dim = tl.arange(0, DIM_BLOCK)
    pair = (dim + DIM // 2) % DIM
    freq = tl.load(inv_freq + dim % (DIM // 2), mask=dim < DIM, other=0) * pos
    dtype: tl.constexpr = kv.dtype.element_ty
    cos = (libdevice.cos(freq) * ROPE_SCALE).to(dtype).to(tl.float32)
    sin = (libdevice.sin(freq) * ROPE_SCALE).to(dtype).to(tl.float32)

    mask = (head[:, None] < HEADS) & (dim[None, :] < DIM)
    kv_base = (token * LAYERS + layer) * (2 * HEADS * DIM)
    elem = head[:, None] * DIM + dim[None, :]
    key = tl.load(kv + kv_base + elem, mask=mask, other=0).to(tl.float32)
    rotated = tl.load(
        kv + kv_base + head[:, None] * DIM + pair[None, :], mask=mask, other=0,
    ).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(key * key, 1) / DIM + EPS)
    w = tl.load(norm_weight + layer * DIM + dim, mask=dim < DIM, other=0).to(tl.float32)
    w_pair = tl.load(norm_weight + layer * DIM + pair, mask=dim < DIM, other=0).to(tl.float32)
    key = (key * inv_rms[:, None] * w[None, :]).to(dtype).to(tl.float32)
    rotated = (rotated * inv_rms[:, None] * w_pair[None, :]).to(dtype).to(tl.float32)
    rotated = tl.where(dim[None, :] < DIM // 2, -rotated, rotated)
    # Match the eager BF16 products before summing the two rotary terms.
    key = (key * cos[None, :]).to(dtype).to(tl.float32)
    rotated = (rotated * sin[None, :]).to(dtype).to(tl.float32)
    cache_offset = (layer * SLOTS + dest) * HEADS * DIM + elem
    tl.store(k_cache + cache_offset, key + rotated, mask=mask)
    value = tl.load(kv + kv_base + HEADS * DIM + elem, mask=mask, other=0)
    tl.store(v_cache + cache_offset, value, mask=mask)


def fused_draft_kv_write(
    kv, norm_weight, inv_freq, positions, slots, retained_counts, k_cache, v_cache, *, eps, rope_scale,
):
    layers, num_slots, heads, dim = k_cache.shape
    width = slots.shape[1]
    _fused_kv_norm_rope_write[(slots.numel(), layers)](
        kv, norm_weight, inv_freq, positions, slots, retained_counts, k_cache, v_cache,
        width, heads, dim, layers, num_slots, eps, rope_scale,
        triton.next_power_of_2(heads), triton.next_power_of_2(dim),
    )


@triton.jit
def _prepare_commit_slots(
    meta, table, counts, positions, slots, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
    RING_CAP: tl.constexpr, WINDOW: tl.constexpr, TABLE_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    cache_row = tl.load(meta + row * 4)
    logical_start = tl.load(meta + row * 4 + 1)
    physical_start = tl.load(meta + row * 4 + 2)
    keep = tl.load(meta + row * 4 + 3)
    pos = logical_start + col
    valid = (cache_row >= 0) & (col < keep)
    if RING_CAP:
        slot = 1 + cache_row * RING_CAP + pos % RING_CAP
        slot = tl.where(valid & (col >= keep - WINDOW), slot, -1)
    else:
        slot = tl.load(table + cache_row * TABLE_STRIDE + physical_start + col, mask=valid, other=-1)
    tl.store(counts + row, keep)
    tl.store(positions + row * WIDTH + col, pos, mask=col < WIDTH)
    tl.store(slots + row * WIDTH + col, slot, mask=col < WIDTH)


def prepare_draft_commit_slots(meta, table, width, *, ring_capacity=0, window=0):
    batch = meta.size(0)
    positions = torch.empty((batch, width), dtype=torch.int32, device=meta.device)
    slots = torch.empty_like(positions)
    counts = torch.empty((batch,), dtype=torch.int32, device=meta.device)
    _prepare_commit_slots[(batch,)](
        meta, table, counts, positions, slots, width, triton.next_power_of_2(width),
        ring_capacity, window, table.stride(0) if table is not None else 0, num_warps=1,
    )
    return positions, slots, counts
