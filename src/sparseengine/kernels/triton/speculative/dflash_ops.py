# Adapted from SGLang (python/sglang/kernels/ops/speculative/dflash.py, Apache-2.0).
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl


@triton.jit
def _dflash_grouped_conv(
    hidden, delta, base, out,
    DIM: tl.constexpr, LENGTH: tl.constexpr, TAPS: tl.constexpr, GROUP_SIZE: tl.constexpr,
    H_STRIDE: tl.constexpr, DELTA_ROW: tl.constexpr, DELTA_TAP: tl.constexpr,
    BASE_TAP: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < DIM
    group = col // GROUP_SIZE
    position = row % LENGTH
    dtype: tl.constexpr = hidden.dtype.element_ty
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for tap in tl.static_range(min(TAPS, LENGTH)):
        coef = tl.load(base + tap * BASE_TAP + col, mask=mask, other=0).to(tl.float32)
        dynamic = tl.load(delta + row * DELTA_ROW + tap * DELTA_TAP + group, mask=mask, other=0)
        x = tl.load(hidden + (row - tap) * H_STRIDE + col, mask=mask & (position >= tap), other=0)
        x = x.to(tl.float32)
        # Preserve the intermediate dtype boundaries in the DFlash2 eager convolution.
        product = (coef * x).to(dtype).to(tl.float32)
        acc = (acc + product).to(dtype).to(tl.float32)
        acc = tl.fma(dynamic.to(tl.float32), x, acc).to(dtype).to(tl.float32)
    tl.store(out + row * DIM + col, acc, mask=mask)


def dflash_grouped_conv(hidden, dynamic, base, group_size):
    batch, length, dim = hidden.shape
    taps = base.size(0)
    x = hidden.view(-1, dim)
    dynamic = dynamic.view(-1, taps, dim // group_size)
    result = torch.empty(hidden.shape, dtype=hidden.dtype, device=hidden.device)
    block = 1024
    _dflash_grouped_conv[(batch * length, triton.cdiv(dim, block))](
        x, dynamic, base, result, dim, length, taps, group_size,
        x.stride(0), dynamic.stride(0), dynamic.stride(1), base.stride(0), block,
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _selector_walk(
    scores, candidates, tokens, confidences, uniforms, temperatures, greedy_mask, q_out,
    SAMPLED: tl.constexpr, STEPS: tl.constexpr, TOP_K: tl.constexpr,
    BLOCK: tl.constexpr, RETURN_CONF: tl.constexpr,
):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    previous = 0
    for pos in range(STEPS):
        output = row * STEPS + pos
        base = (output * TOP_K + previous) * TOP_K
        values = tl.load(scores + base + lane, mask=lane < TOP_K, other=-float("inf")).to(tl.float32)
        is_nan = values != values
        best = tl.max(tl.where(is_nan, -float("inf"), values), 0)
        has_nan = tl.sum(is_nan.to(tl.int32), 0) > 0
        hit = tl.where(has_nan, is_nan, values == best) & (lane < TOP_K)
        previous = tl.min(tl.where(hit, lane, TOP_K), 0)
        if SAMPLED:
            greedy = tl.load(greedy_mask + row)
            if not greedy:
                temperature = tl.load(temperatures + row)
                scaled = (values - best) / temperature
                p = tl.exp(scaled)
                p /= tl.sum(p, 0)
                u = tl.load(uniforms + output)
                previous = tl.minimum(tl.sum((u >= tl.cumsum(p, 0)).to(tl.int32), 0), TOP_K - 1)
            else:
                p = (lane == previous).to(tl.float32)
            tl.store(q_out + output * TOP_K + lane, p, mask=lane < TOP_K)
        tl.store(tokens + output, tl.load(candidates + output * TOP_K + previous))
        if RETURN_CONF:
            confidence = tl.sum(tl.where(lane == previous, tl.exp(values - best), 0.), 0) / tl.sum(tl.exp(values - best), 0)
            tl.store(confidences + output, confidence)


def selector_walk_triton(candidates, scores, *, return_confidences, uniforms=None, temperatures=None, greedy_mask=None):
    batch, steps, top_k = candidates.shape
    tokens = torch.empty((batch, steps), dtype=torch.long, device=candidates.device)
    conf = torch.empty((batch, steps), dtype=torch.float32, device=candidates.device) if return_confidences else None
    q = torch.empty_like(candidates, dtype=torch.float32) if uniforms is not None else None
    _selector_walk[(batch,)](
        scores.contiguous(), candidates.contiguous(), tokens, conf, uniforms, temperatures, greedy_mask, q,
        q is not None, steps, top_k, triton.next_power_of_2(top_k),
        return_confidences, num_warps=1,
    )
    return (tokens, conf, q) if q is not None else (tokens, conf)


@triton.jit
def _fill_draft_page_table(
    meta, target, table, lengths, write_slots,
    WIDTH: tl.constexpr, DRAFT_WIDTH: tl.constexpr, SCRATCH_BASE: tl.constexpr,
    SCRATCH_STRIDE: tl.constexpr, TARGET_STRIDE: tl.constexpr, RING_CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    col = tile * BLOCK + lane
    physical_row = tl.load(meta + row * 3)
    length = tl.load(meta + row * 3 + 1)
    start = tl.load(meta + row * 3 + 2)
    scratch = SCRATCH_BASE + row * SCRATCH_STRIDE
    if RING_CAP:
        loc = 1 + physical_row * RING_CAP + (start + col) % RING_CAP
        dest = 1 + physical_row * RING_CAP + (start + length + lane) % RING_CAP
        loc = tl.where(physical_row >= 0, loc, scratch + tl.minimum(col, DRAFT_WIDTH - 1))
        dest = tl.where(physical_row >= 0, dest, scratch + lane)
    else:
        dest = scratch + lane
        loc = tl.load(target + physical_row * TARGET_STRIDE + col, mask=col < length, other=0)
        loc = tl.where(col < length, loc, scratch + tl.minimum(col - length, DRAFT_WIDTH - 1))
    tl.store(table + row * WIDTH + col, loc, mask=col < WIDTH)
    if tile == 0:
        tl.store(lengths + row, length + DRAFT_WIDTH)
        tl.store(write_slots + row * DRAFT_WIDTH + lane, dest, mask=lane < DRAFT_WIDTH)


def fill_draft_page_table(
    meta, target, page_table, kv_seqlens, write_slots, *, block_size, scratch_base,
    scratch_stride, ring_capacity,
):
    batch, width = page_table.shape
    block = max(128, triton.next_power_of_2(block_size))
    _fill_draft_page_table[(batch, triton.cdiv(width, block))](
        meta, target, page_table, kv_seqlens, write_slots, width, block_size,
        scratch_base, scratch_stride, target.stride(0) if target is not None else 0,
        ring_capacity, block,
    )
