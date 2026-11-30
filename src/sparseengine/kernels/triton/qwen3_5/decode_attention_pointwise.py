from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_rotate_head(
    head,
    weight,
    out,
    cache,
    positions,
    token,
    position_stride,
    axis_stride,
    cache_stride,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    MROPE: tl.constexpr,
    H_END: tl.constexpr,
    W_END: tl.constexpr,
):
    dim = tl.arange(0, BLOCK)
    x = tl.load(head + dim, dim < HEAD_DIM, other=0).to(tl.float32)
    w = tl.load(weight + dim, dim < HEAD_DIM, other=0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + EPS)
    dtype: tl.constexpr = head.dtype.element_ty
    # Preserve the norm output's rounding before applying RoPE.
    norm = (x * inv_rms * (1.0 + w)).to(dtype).to(tl.float32)

    half: tl.constexpr = ROTARY_DIM // 2
    freq = dim % half
    rot = dim < ROTARY_DIM
    paired = tl.where(dim < half, dim + half, dim - half)
    pair_x = tl.load(head + paired, rot, other=0).to(tl.float32)
    pair_w = tl.load(weight + paired, rot, other=0).to(tl.float32)
    pair_norm = (pair_x * inv_rms * (1.0 + pair_w)).to(dtype).to(tl.float32)
    pos_ptr = positions + token * position_stride
    if MROPE:
        axis = tl.where((freq % 3 == 1) & (freq < H_END), 1, 0)
        axis = tl.where((freq % 3 == 2) & (freq < W_END), 2, axis)
        pos = tl.load(pos_ptr + axis * axis_stride)
    else:
        pos = tl.load(pos_ptr)
    cos_ptr = cache + pos.to(tl.int64) * cache_stride + freq
    cos = tl.load(cos_ptr, rot, other=1).to(tl.float32)
    sin = tl.load(cos_ptr + half, rot, other=0).to(tl.float32)
    rotated = norm * cos + tl.where(dim < half, -pair_norm, pair_norm) * sin
    tl.store(out + dim, tl.where(rot, rotated, norm), dim < HEAD_DIM)


@triton.jit
def _qk_norm_rope_kernel(
    q, k, q_weight, k_weight, q_out, k_out, cache, positions,
    q_token_stride, k_token_stride, q_head_stride, k_head_stride,
    position_stride, axis_stride, cache_stride,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    Q_EPS: tl.constexpr,
    K_EPS: tl.constexpr,
    MROPE: tl.constexpr,
    H_END: tl.constexpr,
    W_END: tl.constexpr,
):
    head = tl.program_id(0)
    token = tl.program_id(1)
    if head < Q_HEADS:
        _norm_rotate_head(
            q + token * q_token_stride + head * q_head_stride,
            q_weight, q_out + (token * Q_HEADS + head) * HEAD_DIM,
            cache, positions, token, position_stride, axis_stride, cache_stride,
            HEAD_DIM, ROTARY_DIM, BLOCK, Q_EPS, MROPE, H_END, W_END,
        )
    else:
        head -= Q_HEADS
        _norm_rotate_head(
            k + token * k_token_stride + head * k_head_stride,
            k_weight, k_out + (token * K_HEADS + head) * HEAD_DIM,
            cache, positions, token, position_stride, axis_stride, cache_stride,
            HEAD_DIM, ROTARY_DIM, BLOCK, K_EPS, MROPE, H_END, W_END,
        )


def fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_eps: float,
    k_eps: float,
    cache: torch.Tensor,
    positions: torch.Tensor,
    sections: tuple[int, ...] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize packed, feature-contiguous Q/K heads and rotate their leading slice."""
    tokens, q_heads, head_dim = q.shape
    k_heads = k.shape[1]
    multi_axis = positions.ndim == 2
    if multi_axis and (positions.shape[0] != 3 or sections is None):
        raise ValueError("Qwen3.5 M-RoPE needs three position axes and sections.")
    q_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    if tokens:
        _qk_norm_rope_kernel[(q_heads + k_heads, tokens)](
            q, k, q_weight, k_weight, q_out, k_out, cache, positions,
            q.stride(0), k.stride(0), q.stride(1), k.stride(1),
            positions.stride(-1), positions.stride(0) if multi_axis else 0,
            cache.stride(0),
            Q_HEADS=q_heads,
            K_HEADS=k_heads,
            HEAD_DIM=head_dim,
            ROTARY_DIM=cache.shape[-1],
            BLOCK=triton.next_power_of_2(head_dim),
            Q_EPS=q_eps,
            K_EPS=k_eps,
            MROPE=multi_axis,
            H_END=3 * sections[1] if multi_axis else 0,
            W_END=3 * sections[2] if multi_axis else 0,
            enable_fp_fusion=False,
        )
    return q_out, k_out


@triton.jit
def _sigmoid_gate_kernel(x, gate, out, x_stride, gate_stride, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    dim = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = tl.program_id(1)
    value = tl.load(x + token * x_stride + dim, dim < WIDTH, other=0).to(tl.float32)
    logit = tl.load(gate + token * gate_stride + dim, dim < WIDTH, other=0)
    multiplier = tl.sigmoid(logit.to(tl.float32)).to(logit.dtype).to(tl.float32)
    tl.store(out + token * WIDTH + dim, value * multiplier, dim < WIDTH)


def fused_sigmoid_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Multiply attention output by a gate sliced from a packed projection."""
    tokens, width = x.shape
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if tokens:
        block = 256
        _sigmoid_gate_kernel[(triton.cdiv(width, block), tokens)](
            x, gate, out, x.stride(0), gate.stride(0), width, block,
        )
    return out
