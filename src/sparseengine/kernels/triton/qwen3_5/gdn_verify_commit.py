# SPDX-License-Identifier: Apache-2.0

import triton
import triton.language as tl


# Adapted from SGLang (python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py, Apache-2.0).
@triton.jit
def _reconstruct_gdn_ssm(
    states, src_rows, dst_rows, steps, u, k, g, dst_bases,
    ROWS: tl.constexpr, B_CAP: tl.constexpr, W_CAP: tl.constexpr,
    WIDTH: tl.constexpr, HV: tl.constexpr, H: tl.constexpr,
    K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
    V_TILES: tl.constexpr, STEPS_ARE_COUNTS: tl.constexpr, EXTERNAL_DSTS: tl.constexpr,
):
    layer = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1)
    tile = tl.program_id(2)
    end = tl.load(steps + batch)
    if not STEPS_ARE_COUNTS:
        end += 1
    if end <= 0 or end > WIDTH:
        return
    src = tl.load(src_rows + batch).to(tl.int64)
    dst = tl.load(dst_rows + batch).to(tl.int64)
    hv = tile // V_TILES
    hk = hv // (HV // H)
    vk = tl.arange(0, BK)
    vv = tile % V_TILES * BV + tl.arange(0, BV)
    valid = (vk[:, None] < K) & (vv[None, :] < V)
    head = hv * K * V + vk[:, None] * V + vv[None, :]
    src_offset = (layer * ROWS + src) * HV * K * V + head
    if EXTERNAL_DSTS:
        dest = tl.load(dst_bases + dst).to(tl.pointer_type(states.dtype.element_ty))
        dst_offset = layer * HV * K * V + head
    else:
        dest = states
        dst_offset = (layer * ROWS + dst) * HV * K * V + head
    h = tl.load(states + src_offset, mask=valid, other=0).to(tl.float32)
    first_token = (layer * B_CAP + batch) * W_CAP
    for t in range(end):
        token = first_token + t
        gate = tl.load(g + token * HV + hv)
        key = tl.load(k + (token * H + hk) * K + vk, mask=vk < K, other=0)
        delta = tl.load(u + (token * HV + hv) * V + vv, mask=vv < V, other=0)
        # Round the decay multiply before the FMA, as in target verify.
        h = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [h, tl.exp(gate)],
            dtype=tl.float32, is_pure=True, pack=1,
        )
        h = tl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [key[:, None], delta[None, :], h],
            dtype=tl.float32, is_pure=True, pack=1,
        )
        h = h.to(states.dtype.element_ty).to(tl.float32)
    tl.store(dest + dst_offset, h, mask=valid)


def reconstruct_gdn_ssm_from_tuples(
    states, src_rows, dst_rows, steps, u, k, g, *, width, steps_are_counts=False, dst_bases=None,
):
    """Replay the accepted prefix. A negative step or a zero count skips the row."""
    layers, rows, value_heads, key_dim, value_dim = states.shape
    _, batch_cap, width_cap, key_heads, _ = k.shape
    block_v = 32
    v_tiles = triton.cdiv(value_dim, block_v)
    _reconstruct_gdn_ssm[(layers, src_rows.numel(), value_heads * v_tiles)](
        states, src_rows, dst_rows, steps, u, k, g, dst_bases, rows, batch_cap, width_cap, width,
        value_heads, key_heads, key_dim, value_dim, triton.next_power_of_2(key_dim),
        block_v, v_tiles, steps_are_counts, dst_bases is not None,
    )


# Adapted from SGLang (python/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py, Apache-2.0).
@triton.jit
def _scatter_gdn_conv_window(
    states, raw, src_rows, dst_rows, counts, dst_bases,
    ROWS: tl.constexpr, B_CAP: tl.constexpr, W_CAP: tl.constexpr,
    WIDTH: tl.constexpr, DIM: tl.constexpr, WINDOW: tl.constexpr, BLOCK: tl.constexpr,
    STEPS_ARE_COUNTS: tl.constexpr, EXTERNAL_DSTS: tl.constexpr,
):
    batch = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    keep = tl.load(counts + batch)
    if not STEPS_ARE_COUNTS:
        keep += 1
    if keep <= 0 or keep > WIDTH:
        return
    src = tl.load(src_rows + batch).to(tl.int64)
    dst = tl.load(dst_rows + batch).to(tl.int64)
    channels = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    src_base = ((layer * ROWS + src) * DIM + channels) * WINDOW
    if EXTERNAL_DSTS:
        dest = tl.load(dst_bases + dst).to(tl.pointer_type(states.dtype.element_ty))
        dst_base = (layer * DIM + channels) * WINDOW
    else:
        dest = states
        dst_base = ((layer * ROWS + dst) * DIM + channels) * WINDOW
    raw_base = (layer * B_CAP + batch) * W_CAP
    # Walk forward so an in-place shift never overwrites an old column before reading it.
    for col in tl.static_range(WINDOW):
        idx = keep + col
        if idx < WINDOW:
            data = tl.load(states + src_base + idx, mask=channels < DIM, other=0)
        else:
            offset = (raw_base + idx - WINDOW) * DIM + channels
            data = tl.load(raw + offset, mask=channels < DIM, other=0)
        tl.store(dest + dst_base + col, data, mask=channels < DIM)


def commit_gdn_conv_window(states, raw, src_rows, dst_rows, counts, *, width, dst_bases=None, steps_are_counts=True):
    layers, rows, dim, window = states.shape
    _, batch_cap, width_cap, _ = raw.shape
    block = 128
    _scatter_gdn_conv_window[(src_rows.numel(), layers, triton.cdiv(dim, block))](
        states, raw, src_rows, dst_rows, counts, dst_bases, rows, batch_cap, width_cap, width,
        dim, window, block, steps_are_counts, dst_bases is not None,
    )
