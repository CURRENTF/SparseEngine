"""DFlash and DFlash2 parallel block-diffusion speculative drafters for SparseEngine.

Implements Z-Lab's DFlash (block-diffusion drafter conditioned on multi-layer
target hidden states) with:
- Shared target ``embed_tokens`` and ``lm_head`` (zero duplicate vocabulary VRAM).
- Zero-copy in-place NHD KV buffers (`[capacity, num_kv_heads, head_dim]`) where
  temporary block-noise KV is written at `[cached_len : cached_len + block_size]`
  and automatically discarded without incrementing `cached_len`.
- Native H100 FA3 non-causal GQA attention (`SglFa3DecodeKernel.run_contiguous_explicit_varlen`)
  with portable SDPA fallback on non-Hopper devices.
- Prefix-cache-aware bounded LRU of projected DFlash KV states for multi-turn reuse.
- DSpark confidence-scheduled dynamic verification width selection.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file

from sparseengine.engine.sequence import Sequence
from sparseengine.engine.speculative.confidence_scheduler import ConfidenceScheduler
from sparseengine.engine.speculative.protocol import (
    SpeculativeProposal,
    VerificationOutcome,
)
from sparseengine.utils.log import logger


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_nhd(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # x: [L, H, D], cos/sin: [L, D]
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    return (x * cos_u) + (_rotate_half(x) * sin_u)


class _DFlashRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.weight.shape[0],), self.weight, self.variance_epsilon)


class _DFlashRotaryEmbedding(nn.Module):
    """FP32-frequency RoPE matching HuggingFace Qwen3RotaryEmbedding exactly."""

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int,
        rope_theta: float = 1_000_000.0,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device)
                / self.head_dim
            )
        )
        # Keep inv_freq strictly in FP32; never downcast to BF16!
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def ensure_fp32(self, device: torch.device) -> None:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device)
                / self.head_dim
            )
        )
        self.inv_freq = inv_freq

    @torch.no_grad()
    def forward(
        self,
        position_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [L] -> cos, sin: [L, D]
        freqs = torch.outer(position_ids.float(), self.inv_freq.float())
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


class _DFlashMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self._gate_up_weight: torch.Tensor | None = None

    def fuse_weights(self) -> None:
        self._gate_up_weight = torch.cat(
            (self.gate_proj.weight.data, self.up_proj.weight.data), dim=0
        ).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._gate_up_weight is not None:
            gate_up = F.linear(x, self._gate_up_weight)
            gate, up = gate_up.split(self.intermediate_size, dim=-1)
            return self.down_proj(F.silu(gate) * up)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DFlashAttention(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        attention_bias: bool = False,
        sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = int(num_attention_heads)
        self.num_kv_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.sliding_window = sliding_window

        self.q_proj = nn.Linear(hidden_size, self.q_dim, bias=attention_bias)
        self.k_proj = nn.Linear(hidden_size, self.kv_dim, bias=attention_bias)
        self.v_proj = nn.Linear(hidden_size, self.kv_dim, bias=attention_bias)
        self.o_proj = nn.Linear(self.q_dim, hidden_size, bias=attention_bias)
        self.q_norm = _DFlashRMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = _DFlashRMSNorm(self.head_dim, eps=rms_norm_eps)
        self._qkv_weight: torch.Tensor | None = None
        self._kv_weight: torch.Tensor | None = None

    def fuse_weights(self) -> None:
        if self.q_proj.bias is None and self.k_proj.bias is None and self.v_proj.bias is None:
            self._qkv_weight = torch.cat(
                (self.q_proj.weight.data, self.k_proj.weight.data, self.v_proj.weight.data),
                dim=0,
            ).contiguous()
            self._kv_weight = torch.cat(
                (self.k_proj.weight.data, self.v_proj.weight.data),
                dim=0,
            ).contiguous()

    def project_context_kv(
        self,
        target_hidden: torch.Tensor,
        cos_ctx: torch.Tensor,
        sin_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project target hidden features [L, H] -> NHD (K, V) [L, Hk, D]."""
        ctx_len = int(target_hidden.shape[0])
        if self._kv_weight is not None:
            kv = F.linear(target_hidden, self._kv_weight)
            k_raw, v_raw = kv.split(self.kv_dim, dim=-1)
            k_ctx = k_raw.view(ctx_len, self.num_kv_heads, self.head_dim)
            v_ctx = v_raw.view(ctx_len, self.num_kv_heads, self.head_dim)
        else:
            k_ctx = self.k_proj(target_hidden).view(ctx_len, self.num_kv_heads, self.head_dim)
            v_ctx = self.v_proj(target_hidden).view(ctx_len, self.num_kv_heads, self.head_dim)
        k_ctx = _apply_rope_nhd(self.k_norm(k_ctx), cos_ctx, sin_ctx)
        return k_ctx, v_ctx

    def forward(
        self,
        hidden_states: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        cached_len: int,
        cos_noise: torch.Tensor,
        sin_noise: torch.Tensor,
        fa3_kernel=None,
        cu_q: torch.Tensor | None = None,
        cu_k: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Zero-copy non-causal block attention over cached KV + temporary block KV."""
        q_len = int(hidden_states.shape[0])
        if self._qkv_weight is not None:
            qkv = F.linear(hidden_states, self._qkv_weight)
            q_raw, k_raw, v_raw = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q_raw.view(q_len, self.num_heads, self.head_dim)
            k_noise = k_raw.view(q_len, self.num_kv_heads, self.head_dim)
            v_noise = v_raw.view(q_len, self.num_kv_heads, self.head_dim)
        else:
            q = self.q_proj(hidden_states).view(q_len, self.num_heads, self.head_dim)
            k_noise = self.k_proj(hidden_states).view(q_len, self.num_kv_heads, self.head_dim)
            v_noise = self.v_proj(hidden_states).view(q_len, self.num_kv_heads, self.head_dim)
        q = _apply_rope_nhd(self.q_norm(q), cos_noise, sin_noise)
        k_noise = _apply_rope_nhd(self.k_norm(k_noise), cos_noise, sin_noise)

        # Write temporary noise KV right after cached_len; caller keeps cached_len unchanged.
        total_kv = cached_len + q_len
        k_buf[cached_len:total_kv].copy_(k_noise)
        v_buf[cached_len:total_kv].copy_(v_noise)

        start_kv = 0
        if self.sliding_window is not None and cached_len > self.sliding_window:
            start_kv = cached_len - self.sliding_window
        k_view = k_buf[start_kv:total_kv]
        v_view = v_buf[start_kv:total_kv]
        eff_kv = total_kv - start_kv

        if fa3_kernel is not None and cu_q is not None and cu_k is not None:
            attn_out = torch.empty_like(q)
            if start_kv > 0:
                cu_k_eff = torch.tensor([0, eff_kv], dtype=torch.int32, device=q.device)
            else:
                cu_k_eff = cu_k
            fa3_kernel.run_contiguous_explicit_varlen(
                q,
                k_view,
                v_view,
                attn_out,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k_eff,
                max_seqlen_q=q_len,
                max_seqlen_k=eff_kv,
                causal=False,
            )
            return self.o_proj(attn_out.reshape(q_len, -1))

        # Portable fallback: expand KV heads if needed so PyTorch Flash SDPA dispatches.
        q_sdpa = q.transpose(0, 1).unsqueeze(0)  # [1, Hq, q_len, D]
        k_sdpa = k_view.transpose(0, 1).unsqueeze(0)  # [1, Hk, eff_kv, D]
        v_sdpa = v_view.transpose(0, 1).unsqueeze(0)
        if self.num_heads != self.num_kv_heads:
            repeat = self.num_heads // self.num_kv_heads
            k_sdpa = k_sdpa.repeat_interleave(repeat, dim=1)
            v_sdpa = v_sdpa.repeat_interleave(repeat, dim=1)
        attn_out = F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            is_causal=False,
            scale=self.scaling,
        )
        attn_out = attn_out[0].transpose(0, 1).reshape(q_len, -1)
        return self.o_proj(attn_out)


    def forward_batch(
        self,
        hidden_states: torch.Tensor,
        k_bufs_per_seq: list[torch.Tensor],
        v_bufs_per_seq: list[torch.Tensor],
        cached_lens: list[int],
        block_size: int,
        cos_noise: torch.Tensor,
        sin_noise: torch.Tensor,
        fa3_kernel=None,
        cu_q_single: torch.Tensor | None = None,
        cu_k_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Batched QKV/O projections with per-seq zero-copy non-causal attention."""
        bsz = len(cached_lens)
        total_q = bsz * block_size
        if self._qkv_weight is not None:
            qkv = F.linear(hidden_states, self._qkv_weight)
            q_raw, k_raw, v_raw = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = q_raw.view(total_q, self.num_heads, self.head_dim)
            k_noise = k_raw.view(total_q, self.num_kv_heads, self.head_dim)
            v_noise = v_raw.view(total_q, self.num_kv_heads, self.head_dim)
        else:
            q = self.q_proj(hidden_states).view(total_q, self.num_heads, self.head_dim)
            k_noise = self.k_proj(hidden_states).view(total_q, self.num_kv_heads, self.head_dim)
            v_noise = self.v_proj(hidden_states).view(total_q, self.num_kv_heads, self.head_dim)
        q = _apply_rope_nhd(self.q_norm(q), cos_noise, sin_noise)
        k_noise = _apply_rope_nhd(self.k_norm(k_noise), cos_noise, sin_noise)

        attn_out = torch.empty_like(q)
        device = q.device
        for i in range(bsz):
            q_s = i * block_size
            q_e = q_s + block_size
            c_len = cached_lens[i]
            total_kv = c_len + block_size
            k_buf = k_bufs_per_seq[i]
            v_buf = v_bufs_per_seq[i]
            k_buf[c_len:total_kv].copy_(k_noise[q_s:q_e])
            v_buf[c_len:total_kv].copy_(v_noise[q_s:q_e])

            start_kv = 0
            if self.sliding_window is not None and c_len > self.sliding_window:
                start_kv = c_len - self.sliding_window
            k_view = k_buf[start_kv:total_kv]
            v_view = v_buf[start_kv:total_kv]
            eff_kv = total_kv - start_kv

            if fa3_kernel is not None and cu_q_single is not None:
                if cu_k_rows is not None and start_kv == 0:
                    cu_k_i = cu_k_rows[i]
                else:
                    cu_k_i = torch.tensor([0, eff_kv], dtype=torch.int32, device=device)
                fa3_kernel.run_contiguous_explicit_varlen(
                    q[q_s:q_e],
                    k_view,
                    v_view,
                    attn_out[q_s:q_e],
                    cu_seqlens_q=cu_q_single,
                    cu_seqlens_k=cu_k_i,
                    max_seqlen_q=block_size,
                    max_seqlen_k=eff_kv,
                    causal=False,
                )
            else:
                q_sdpa = q[q_s:q_e].transpose(0, 1).unsqueeze(0)
                k_sdpa = k_view.transpose(0, 1).unsqueeze(0)
                v_sdpa = v_view.transpose(0, 1).unsqueeze(0)
                if self.num_heads != self.num_kv_heads:
                    repeat = self.num_heads // self.num_kv_heads
                    k_sdpa = k_sdpa.repeat_interleave(repeat, dim=1)
                    v_sdpa = v_sdpa.repeat_interleave(repeat, dim=1)
                out_i = F.scaled_dot_product_attention(
                    q_sdpa, k_sdpa, v_sdpa, is_causal=False, scale=self.scaling
                )
                attn_out[q_s:q_e].copy_(out_i[0].transpose(0, 1))

        return self.o_proj(attn_out.reshape(total_q, -1))


def _grouped_dynamic_convolve(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Two-tap causal grouped dynamic convolution matching DFlash2DraftModel."""
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.view(batch, length, groups, group_size)
    dyn = dynamic.view(batch, length, base.shape[0], groups, 1)
    output = torch.zeros_like(blocks)
    for offset in range(min(int(base.shape[0]), length)):
        values = (
            blocks
            if offset == 0
            else F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
        )
        kernel = base[offset].view(1, 1, groups, group_size).to(hidden.dtype)
        output = output + kernel * values
        output = torch.addcmul(output, dyn[:, :, offset], values)
    return output.view_as(hidden)


class GroupedDynamicCausalConv(nn.Module):
    """DFlash2 pre/post grouped dynamic causal convolution over a draft block."""

    def __init__(self, hidden_size: int, kernel_size: int, group_size: int) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.group_size = int(group_size)
        groups = int(hidden_size) // self.group_size
        self.base_kernel = nn.Parameter(
            torch.zeros(2, self.kernel_size, int(hidden_size))
        )
        self.kernel_projection = nn.Linear(
            int(hidden_size), 2 * self.kernel_size * groups, bias=False
        )

    def prepare(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        groups = int(hidden.shape[-1]) // self.group_size
        dynamic = self.kernel_projection(hidden).view(
            *hidden.shape[:-1], 2, self.kernel_size, groups
        )
        out = _grouped_dynamic_convolve(
            hidden, dynamic[..., 0, :, :], self.base_kernel[0], self.group_size
        )
        return out, dynamic[..., 1, :, :]

    def finish(self, hidden: torch.Tensor, dynamic: torch.Tensor) -> torch.Tensor:
        return _grouped_dynamic_convolve(
            hidden, dynamic, self.base_kernel[1], self.group_size
        )


class CandidateSelector(nn.Module):
    """DFlash2 low-rank bilinear candidate path selector for coherent block drafting."""

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
    ) -> None:
        super().__init__()
        self.rank = int(rank)
        self.top_k = int(top_k)
        self.predecessor_codebook = nn.Embedding(int(vocab_size), self.rank)
        self.successor_codebook = nn.Embedding(int(vocab_size), self.rank)
        self.hidden_projection = nn.Linear(int(hidden_size), self.rank, bias=False)

    @torch.inference_mode()
    def select_greedy(
        self,
        hidden: torch.Tensor,
        logits: torch.Tensor,
        anchor_ids: torch.Tensor,
        *,
        return_confidences: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Trace coherent greedy path across [B, K, V] logits conditioned on anchor_ids [B]."""
        k_top = min(self.top_k, int(logits.shape[-1]))
        unary, candidates = torch.topk(logits, k_top, dim=-1, sorted=False)
        h_proj = self.hidden_projection(hidden)  # [B, K, R]
        predecessor = anchor_ids
        path_cols: list[torch.Tensor] = []
        conf_cols: list[torch.Tensor] = []
        for pos in range(int(hidden.shape[1])):
            pred_vec = self.predecessor_codebook(predecessor) * h_proj[:, pos]  # [B, R]
            succ_mat = self.successor_codebook(candidates[:, pos])  # [B, top_k, R]
            scores = unary[:, pos] + torch.einsum("br,bkr->bk", pred_vec, succ_mat)
            best_idx = torch.argmax(scores, dim=-1)
            if return_confidences:
                probs = torch.softmax(scores.float(), dim=-1)
                conf_cols.append(probs.gather(-1, best_idx.unsqueeze(-1)).squeeze(-1))
            predecessor = candidates[:, pos].gather(-1, best_idx.unsqueeze(-1)).squeeze(-1)
            path_cols.append(predecessor)
        path = torch.stack(path_cols, dim=1)  # [B, K]
        confs = torch.stack(conf_cols, dim=1) if return_confidences else None
        return path, confs


class _DFlashDecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        attention_bias: bool = False,
        sliding_window: int | None = None,
        conv_kernel_size: int = 0,
        conv_group_size: int = 0,
    ) -> None:
        super().__init__()
        self.self_attn = _DFlashAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            attention_bias=attention_bias,
            sliding_window=sliding_window,
        )
        self.mlp = _DFlashMLP(hidden_size, intermediate_size)
        self.input_layernorm = _DFlashRMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = _DFlashRMSNorm(hidden_size, eps=rms_norm_eps)
        if conv_kernel_size > 0 and conv_group_size > 0:
            self.attention_conv: GroupedDynamicCausalConv | None = GroupedDynamicCausalConv(
                hidden_size, conv_kernel_size, conv_group_size
            )
            self.mlp_conv: GroupedDynamicCausalConv | None = GroupedDynamicCausalConv(
                hidden_size, conv_kernel_size, conv_group_size
            )
        else:
            self.attention_conv = None
            self.mlp_conv = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        cached_len: int,
        cos_noise: torch.Tensor,
        sin_noise: torch.Tensor,
        fa3_kernel=None,
        cu_q: torch.Tensor | None = None,
        cu_k: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_dyn = None
        if self.attention_conv is not None:
            h3d, attn_dyn = self.attention_conv.prepare(hidden_states.unsqueeze(0))
            hidden_states = h3d.squeeze(0)
        hidden_states = self.self_attn(
            hidden_states,
            k_buf,
            v_buf,
            cached_len,
            cos_noise,
            sin_noise,
            fa3_kernel=fa3_kernel,
            cu_q=cu_q,
            cu_k=cu_k,
        )
        if attn_dyn is not None and self.attention_conv is not None:
            hidden_states = self.attention_conv.finish(
                hidden_states.unsqueeze(0), attn_dyn
            ).squeeze(0)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        mlp_dyn = None
        if self.mlp_conv is not None:
            h3d, mlp_dyn = self.mlp_conv.prepare(hidden_states.unsqueeze(0))
            hidden_states = h3d.squeeze(0)
        hidden_states = self.mlp(hidden_states)
        if mlp_dyn is not None and self.mlp_conv is not None:
            hidden_states = self.mlp_conv.finish(
                hidden_states.unsqueeze(0), mlp_dyn
            ).squeeze(0)
        return residual + hidden_states

    def forward_batch(
        self,
        hidden_states: torch.Tensor,
        k_bufs_per_seq: list[torch.Tensor],
        v_bufs_per_seq: list[torch.Tensor],
        cached_lens: list[int],
        block_size: int,
        cos_noise: torch.Tensor,
        sin_noise: torch.Tensor,
        fa3_kernel=None,
        cu_q_single: torch.Tensor | None = None,
        cu_k_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz = len(cached_lens)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_dyn = None
        if self.attention_conv is not None:
            h3d, attn_dyn = self.attention_conv.prepare(
                hidden_states.view(bsz, block_size, -1)
            )
            hidden_states = h3d.view(bsz * block_size, -1)
        hidden_states = self.self_attn.forward_batch(
            hidden_states,
            k_bufs_per_seq,
            v_bufs_per_seq,
            cached_lens,
            block_size,
            cos_noise,
            sin_noise,
            fa3_kernel=fa3_kernel,
            cu_q_single=cu_q_single,
            cu_k_rows=cu_k_rows,
        )
        if attn_dyn is not None and self.attention_conv is not None:
            hidden_states = self.attention_conv.finish(
                hidden_states.view(bsz, block_size, -1), attn_dyn
            ).view(bsz * block_size, -1)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        mlp_dyn = None
        if self.mlp_conv is not None:
            h3d, mlp_dyn = self.mlp_conv.prepare(
                hidden_states.view(bsz, block_size, -1)
            )
            hidden_states = h3d.view(bsz * block_size, -1)
        hidden_states = self.mlp(hidden_states)
        if mlp_dyn is not None and self.mlp_conv is not None:
            hidden_states = self.mlp_conv.finish(
                hidden_states.view(bsz, block_size, -1), mlp_dyn
            ).view(bsz * block_size, -1)
        return residual + hidden_states


class DFlashDraftModel(nn.Module):
    """Lightweight 5-layer parallel block-diffusion draft model (DFlash v1/v2)."""

    def __init__(self, cfg: dict[str, Any], device: torch.device, dtype: torch.dtype) -> None:
        super().__init__()
        self.raw_config = dict(cfg)
        dflash_cfg = cfg.get("dflash_config") or {}
        self.hidden_size = int(cfg["hidden_size"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.num_hidden_layers = int(cfg["num_hidden_layers"])
        self.num_attention_heads = int(cfg["num_attention_heads"])
        self.num_key_value_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg.get("head_dim", self.hidden_size // self.num_attention_heads))
        self.rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.attention_bias = bool(cfg.get("attention_bias", False))
        self.block_size = int(dflash_cfg.get("block_size", cfg.get("block_size", 16)))
        self.mask_token_id = int(dflash_cfg["mask_token_id"])
        self.target_layer_ids = tuple(int(i) for i in dflash_cfg["target_layer_ids"])
        self.max_position_embeddings = int(cfg.get("max_position_embeddings", 40960))
        rope_params = cfg.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", cfg.get("rope_theta", 1_000_000.0)))
        layer_types = cfg.get("layer_types") or ["full_attention"] * self.num_hidden_layers
        raw_sw = cfg.get("sliding_window")
        self.conv_kernel_size = int(dflash_cfg.get("conv_kernel_size", 0) or 0)
        self.conv_group_size = int(dflash_cfg.get("conv_group_size", 0) or 0)
        self.selector_rank = int(dflash_cfg.get("selector_rank", 0) or 0)
        self.selector_top_k = int(dflash_cfg.get("selector_top_k", 0) or 0)
        self.vocab_size = int(cfg.get("vocab_size", 0) or 0)
        self.is_dflash2 = bool(
            (self.conv_kernel_size > 0 and self.conv_group_size > 0)
            or (self.selector_rank > 0 and self.selector_top_k > 0)
        )

        self.fc = nn.Linear(
            len(self.target_layer_ids) * self.hidden_size,
            self.hidden_size,
            bias=False,
        )
        self.hidden_norm = _DFlashRMSNorm(self.hidden_size, eps=self.rms_norm_eps)
        self.layers = nn.ModuleList(
            [
                _DFlashDecoderLayer(
                    hidden_size=self.hidden_size,
                    intermediate_size=self.intermediate_size,
                    num_attention_heads=self.num_attention_heads,
                    num_key_value_heads=self.num_key_value_heads,
                    head_dim=self.head_dim,
                    rms_norm_eps=self.rms_norm_eps,
                    attention_bias=self.attention_bias,
                    sliding_window=(
                        int(raw_sw)
                        if raw_sw is not None and layer_types[idx] == "sliding_attention"
                        else None
                    ),
                    conv_kernel_size=self.conv_kernel_size,
                    conv_group_size=self.conv_group_size,
                )
                for idx in range(self.num_hidden_layers)
            ]
        )
        self.norm = _DFlashRMSNorm(self.hidden_size, eps=self.rms_norm_eps)
        self.candidate_selector: CandidateSelector | None = (
            CandidateSelector(
                hidden_size=self.hidden_size,
                vocab_size=self.vocab_size,
                rank=self.selector_rank,
                top_k=self.selector_top_k,
            )
            if self.selector_rank > 0 and self.selector_top_k > 0 and self.vocab_size > 0
            else None
        )
        self.rotary_emb = _DFlashRotaryEmbedding(
            self.head_dim,
            self.max_position_embeddings,
            rope_theta=rope_theta,
            device=device,
        )
        self.to(device=device, dtype=dtype)
        # Restore FP32 RoPE inverse frequencies after model dtype cast!
        self.rotary_emb.ensure_fp32(device)
        self.eval()

        # Bind Hopper FA3 kernel when available for sub-millisecond non-causal GQA.
        self._fa3_kernel = None
        if device.type == "cuda":
            try:
                from sparseengine.kernels.external.sgl.fa3 import (
                    SglFa3DecodeKernel,
                    sgl_fa3_device_support,
                )

                ok, _ = sgl_fa3_device_support(device.index or 0)
                if ok:
                    self._fa3_kernel = SglFa3DecodeKernel(
                        device=device,
                        max_batch_size=32,
                        softmax_scale=self.head_dim ** -0.5,
                    )
            except Exception:
                self._fa3_kernel = None

        self._cu_q_block = torch.tensor(
            [0, self.block_size], dtype=torch.int32, device=device
        )
        self._cu_k_scratch = torch.zeros(2, dtype=torch.int32, device=device)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> DFlashDraftModel:
        root = Path(model_dir)
        cfg_path = root / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"DFlash config.json not found in {root}.")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        model = cls(cfg, device=device, dtype=dtype)

        safetensors_files = sorted(root.glob("*.safetensors"))
        if not safetensors_files:
            raise FileNotFoundError(f"No .safetensors weight files found in {root}.")
        state_dict: dict[str, torch.Tensor] = {}
        for sf in safetensors_files:
            state_dict.update(load_file(str(sf), device=str(device)))

        # Official DFlash2 checkpoints store candidate_selector.*_codebook directly
        # without the nn.Embedding '.weight' suffix.
        for cb_name in ("predecessor_codebook", "successor_codebook"):
            src_key = f"candidate_selector.{cb_name}"
            dst_key = f"candidate_selector.{cb_name}.weight"
            if src_key in state_dict and dst_key not in state_dict:
                state_dict[dst_key] = state_dict.pop(src_key)

        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            raise RuntimeError(
                f"DFlash checkpoint {root} is missing required weights: {missing[:10]}."
            )
        if unexpected:
            logger.debug("DFlash checkpoint {} had ignored extra keys: {}", root, unexpected[:8])
        model.rotary_emb.ensure_fp32(device)
        model.fuse_projections()
        logger.info(
            "Loaded DFlash draft model from {}: layers={} block_size={} target_layers={} mask_token_id={} fa3={}",
            root,
            model.num_hidden_layers,
            model.block_size,
            list(model.target_layer_ids),
            model.mask_token_id,
            model._fa3_kernel is not None,
        )
        return model

    @torch.inference_mode()
    def project_context_features(
        self,
        raw_target_hidden: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Project concatenated target hidden states [L, num_taps*H] -> per-layer NHD K,V."""
        projected = self.hidden_norm(self.fc(raw_target_hidden))
        cos_ctx, sin_ctx = self.rotary_emb(position_ids, dtype=projected.dtype)
        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        for layer in self.layers:
            k_l, v_l = layer.self_attn.project_context_kv(projected, cos_ctx, sin_ctx)
            k_list.append(k_l)
            v_list.append(v_l)
        return k_list, v_list

    @torch.inference_mode()
    def draft_block(
        self,
        noise_embedding: torch.Tensor,
        noise_position_ids: torch.Tensor,
        k_bufs: list[torch.Tensor],
        v_bufs: list[torch.Tensor],
        cached_len: int,
    ) -> torch.Tensor:
        """Run 5-layer parallel block diffusion for [block_size, H] -> [block_size, H]."""
        hidden = noise_embedding
        q_len = int(hidden.shape[0])
        cos_noise, sin_noise = self.rotary_emb(noise_position_ids, dtype=hidden.dtype)
        cu_q = self._cu_q_block if q_len == self.block_size else torch.tensor(
            [0, q_len], dtype=torch.int32, device=hidden.device
        )
        self._cu_k_scratch[1] = cached_len + q_len
        for idx, layer in enumerate(self.layers):
            hidden = layer(
                hidden,
                k_bufs[idx],
                v_bufs[idx],
                cached_len,
                cos_noise,
                sin_noise,
                fa3_kernel=self._fa3_kernel,
                cu_q=cu_q,
                cu_k=self._cu_k_scratch,
            )
        return self.norm(hidden)

    def fuse_projections(self) -> None:
        """Fuse QKV/KV and Gate+Up weights per layer to halve GEMM launch overhead."""
        for layer in self.layers:
            layer.self_attn.fuse_weights()
            layer.mlp.fuse_weights()

    @torch.inference_mode()
    def draft_block_batch(
        self,
        noise_embeddings: torch.Tensor,
        noise_position_ids: torch.Tensor,
        states: list[_DFlashSeqKV],
    ) -> torch.Tensor:
        """Batched 5-layer block diffusion for [B * block_size, H] -> [B * block_size, H]."""
        hidden = noise_embeddings
        block_size = self.block_size
        cos_noise, sin_noise = self.rotary_emb(noise_position_ids, dtype=hidden.dtype)
        cached_lens = [s.cached_len for s in states]
        cu_k_rows = None
        if self._fa3_kernel is not None:
            bsz = len(cached_lens)
            cu_k_host = torch.zeros((bsz, 2), dtype=torch.int32)
            for i, c_len in enumerate(cached_lens):
                cu_k_host[i, 1] = c_len + block_size
            cu_k_rows = cu_k_host.to(device=hidden.device, non_blocking=True)
        for idx, layer in enumerate(self.layers):
            k_layer_bufs = [s.k_layers[idx] for s in states]
            v_layer_bufs = [s.v_layers[idx] for s in states]
            hidden = layer.forward_batch(
                hidden,
                k_layer_bufs,
                v_layer_bufs,
                cached_lens,
                block_size,
                cos_noise,
                sin_noise,
                fa3_kernel=self._fa3_kernel,
                cu_q_single=self._cu_q_block,
                cu_k_rows=cu_k_rows,
            )
        return self.norm(hidden)


@dataclass
class _DFlashSeqKV:
    """Pre-allocated in-place NHD context KV buffers for one active sequence."""

    k_layers: list[torch.Tensor]  # each [capacity, Hk, D]
    v_layers: list[torch.Tensor]
    token_ids: list[int]
    cached_len: int
    capacity: int

    def ensure_capacity(
        self,
        needed: int,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if needed <= self.capacity and self.k_layers:
            return
        if needed <= 4096:
            new_cap = max(1024, self.capacity * 2)
            while new_cap < needed:
                new_cap *= 2
            new_cap = min(new_cap, 4096) if needed <= 4096 else new_cap
        else:
            # Grow in bounded 2048-token chunks at long contexts instead of 2x doubling
            # (which would over-allocate 32K -> 64K per sequence under high concurrency).
            step = 2048
            new_cap = ((needed + step - 1) // step) * step

        had_existing = bool(self.k_layers)
        if not had_existing:
            self.k_layers = []
            self.v_layers = []
        # Reallocate one layer at a time so transient peak memory is 1 layer, not all layers.
        for l in range(num_layers):
            nk = torch.empty((new_cap, num_kv_heads, head_dim), dtype=dtype, device=device)
            if had_existing:
                if self.cached_len > 0:
                    nk[: self.cached_len].copy_(self.k_layers[l][: self.cached_len])
                self.k_layers[l] = nk
            else:
                self.k_layers.append(nk)

            nv = torch.empty((new_cap, num_kv_heads, head_dim), dtype=dtype, device=device)
            if had_existing:
                if self.cached_len > 0:
                    nv[: self.cached_len].copy_(self.v_layers[l][: self.cached_len])
                self.v_layers[l] = nv
            else:
                self.v_layers.append(nv)
        self.capacity = new_cap


class _DFlashPrefixKVCache:
    """Bounded LRU cache of DFlash projected KV states for multi-turn prefix reuse."""

    def __init__(self, max_entries: int = 32, max_total_tokens: int = 65536) -> None:
        self._max_entries = int(max_entries)
        self._max_total_tokens = int(max_total_tokens)
        self._entries: OrderedDict[tuple[int, int, int], _DFlashSeqKV] = OrderedDict()
        self._total_tokens = 0

    @staticmethod
    def _key(tokens: list[int] | tuple[int, ...]) -> tuple[int, int, int]:
        n = len(tokens)
        head = hash(tuple(tokens[: min(64, n)]))
        tail = hash(tuple(tokens[max(0, n - 64) : n]))
        return (n, head, tail)

    def lookup_prefix(
        self,
        prompt_tokens: tuple[int, ...],
        hit_len: int,
        *,
        extra_room: int,
    ) -> _DFlashSeqKV | None:
        if hit_len <= 0:
            return None
        best_match: tuple[int, _DFlashSeqKV] | None = None
        for key, entry in reversed(self._entries.items()):
            cand_len = min(hit_len, entry.cached_len, len(entry.token_ids))
            if cand_len <= 0:
                continue
            if best_match is not None and cand_len <= best_match[0]:
                continue
            if (
                entry.token_ids[0] == prompt_tokens[0]
                and entry.token_ids[cand_len - 1] == prompt_tokens[cand_len - 1]
                and entry.token_ids[:cand_len] == list(prompt_tokens[:cand_len])
            ):
                best_match = (cand_len, entry)
                if cand_len == hit_len:
                    self._entries.move_to_end(key)
                    break
        if best_match is None:
            return None
        matched_len, entry = best_match
        cap = max(matched_len + extra_room, 1024)
        num_layers = len(entry.k_layers)
        _, hk, hd = entry.k_layers[0].shape
        dtype = entry.k_layers[0].dtype
        device = entry.k_layers[0].device
        k_copy = [torch.empty((cap, hk, hd), dtype=dtype, device=device) for _ in range(num_layers)]
        v_copy = [torch.empty((cap, hk, hd), dtype=dtype, device=device) for _ in range(num_layers)]
        for l in range(num_layers):
            k_copy[l][:matched_len].copy_(entry.k_layers[l][:matched_len])
            v_copy[l][:matched_len].copy_(entry.v_layers[l][:matched_len])
        return _DFlashSeqKV(
            k_layers=k_copy,
            v_layers=v_copy,
            token_ids=list(entry.token_ids[:matched_len]),
            cached_len=matched_len,
            capacity=cap,
        )

    def insert(self, state: _DFlashSeqKV) -> None:
        if state.cached_len <= 0 or state.cached_len > self._max_total_tokens:
            return
        key = self._key(state.token_ids[: state.cached_len])
        if key in self._entries:
            self._entries.move_to_end(key)
            return
        # Evict BEFORE cloning so resident prefix-cache memory never spikes above budget.
        while self._entries and (
            len(self._entries) >= self._max_entries
            or self._total_tokens + state.cached_len > self._max_total_tokens
        ):
            _, evicted = self._entries.popitem(last=False)
            self._total_tokens -= evicted.cached_len
            evicted.k_layers.clear()
            evicted.v_layers.clear()
        self._entries[key] = _DFlashSeqKV(
            k_layers=[k[: state.cached_len].clone() for k in state.k_layers],
            v_layers=[v[: state.cached_len].clone() for v in state.v_layers],
            token_ids=list(state.token_ids[: state.cached_len]),
            cached_len=state.cached_len,
            capacity=state.cached_len,
        )
        self._total_tokens += state.cached_len


class DFlashProposer:
    """Lossless parallel block-diffusion proposer with DSpark confidence scheduling."""

    name = "dflash"

    def __init__(
        self,
        *,
        draft_model: DFlashDraftModel,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        num_speculative_tokens: int,
        confidence_scheduler: ConfidenceScheduler | None = None,
        device: torch.device,
    ) -> None:
        self.draft_model = draft_model
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.device = device
        self.block_size = int(draft_model.block_size)
        self.num_speculative_tokens = min(
            int(num_speculative_tokens), self.block_size - 1
        )
        self.confidence_scheduler = confidence_scheduler
        self._seq_kv: dict[int, _DFlashSeqKV] = {}
        self._prefix_cache = _DFlashPrefixKVCache()
        self._block_ids_buf = torch.full(
            (self.block_size,),
            self.draft_model.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        self._block_offsets = torch.arange(
            self.block_size, dtype=torch.long, device=device
        )

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return self.draft_model.target_layer_ids

    def reserved_kv_bytes(self, max_batch_size: int = 16, max_model_len: int = 8192) -> int:
        """Estimate GPU memory reserved for DFlash active + prefix-cached KV buffers."""
        bytes_per_elem = 2  # bf16 / fp16
        bytes_per_token = (
            self.draft_model.num_hidden_layers
            * 2
            * self.draft_model.num_key_value_heads
            * self.draft_model.head_dim
            * bytes_per_elem
        )
        prefix_tokens = int(self._prefix_cache._max_total_tokens)
        active_tokens = int(max_batch_size) * int(max_model_len)
        # Bounded 2048-token chunked growth needs ~15% slack plus 512 MiB for verify CUDA Graphs.
        return int((prefix_tokens + active_tokens) * bytes_per_token * 1.15) + (512 * 1024 * 1024)

    def _append_kv_inplace(
        self,
        state: _DFlashSeqKV,
        k_new: list[torch.Tensor],
        v_new: list[torch.Tensor],
    ) -> None:
        n = int(k_new[0].shape[0])
        if n <= 0:
            return
        needed = state.cached_len + n + self.block_size
        state.ensure_capacity(
            needed,
            num_layers=self.draft_model.num_hidden_layers,
            num_kv_heads=self.draft_model.num_key_value_heads,
            head_dim=self.draft_model.head_dim,
            dtype=k_new[0].dtype,
            device=self.device,
        )
        start = state.cached_len
        end = start + n
        for l in range(self.draft_model.num_hidden_layers):
            state.k_layers[l][start:end].copy_(k_new[l])
            state.v_layers[l][start:end].copy_(v_new[l])
        state.cached_len = end

    @torch.inference_mode()
    def ingest_prefill_features(
        self,
        seqs: list[Sequence],
        captured_layers: list[torch.Tensor],
        cu_seqlens_q: torch.Tensor,
    ) -> None:
        """Update per-sequence DFlash context KV from newly prefilled target hidden states."""
        if not seqs or not captured_layers:
            return
        cu = cu_seqlens_q.tolist()
        proj_chunk = 4096
        kv_dtype = captured_layers[0].dtype
        for idx, seq in enumerate(seqs):
            start_q = int(cu[idx])
            end_q = int(cu[idx + 1])
            chunk_len = end_q - start_q
            if chunk_len <= 0:
                continue
            seq_id = int(seq.seq_id)
            state = self._seq_kv.get(seq_id)
            if state is None:
                hit_len = int(getattr(seq, "prefix_cache_hit_len", 0))
                if hit_len > 0:
                    state = self._prefix_cache.lookup_prefix(
                        seq.prompt_token_ids,
                        hit_len,
                        extra_room=chunk_len + int(seq.max_tokens) + self.block_size,
                    )
                if state is None:
                    state = _DFlashSeqKV(
                        k_layers=[], v_layers=[], token_ids=[], cached_len=0, capacity=0
                    )
                self._seq_kv[seq_id] = state

            chunk_start_pos = int(seq.num_prefilled_tokens)
            # Pre-size once for the whole sequence chunk to avoid repeated reallocations.
            state.ensure_capacity(
                state.cached_len + chunk_len + self.block_size,
                num_layers=self.draft_model.num_hidden_layers,
                num_kv_heads=self.draft_model.num_key_value_heads,
                head_dim=self.draft_model.head_dim,
                dtype=kv_dtype,
                device=self.device,
            )
            # Project in bounded 4K-token slices to avoid allocating a giant
            # [max_batched_tokens, num_taps * H] concatenated tensor on 32K prefills.
            for off in range(0, chunk_len, proj_chunk):
                sub_end = min(off + proj_chunk, chunk_len)
                q0 = start_q + off
                q1 = start_q + sub_end
                seq_feat = torch.cat([layer[q0:q1] for layer in captured_layers], dim=-1)
                pos_ids = torch.arange(
                    chunk_start_pos + off,
                    chunk_start_pos + sub_end,
                    dtype=torch.long,
                    device=self.device,
                )
                k_new, v_new = self.draft_model.project_context_features(seq_feat, pos_ids)
                self._append_kv_inplace(state, k_new, v_new)
            chunk_tokens = list(seq.token_ids[chunk_start_pos : chunk_start_pos + chunk_len])
            if len(state.token_ids) == chunk_start_pos:
                state.token_ids.extend(chunk_tokens)

    @torch.inference_mode()
    def ingest_verify_features(
        self,
        seqs: list[Sequence],
        captured_layers: list[torch.Tensor] | torch.Tensor | None,
        verify_width: int,
        retained_counts: list[int],
        accepted_input_tokens: list[list[int]],
    ) -> None:
        """Append accepted verify tokens' target hidden features into DFlash KV in one batched projection."""
        if not seqs or captured_layers is None:
            return
        if isinstance(captured_layers, torch.Tensor):
            concat_hidden = captured_layers
        else:
            if not captured_layers:
                return
            concat_hidden = torch.cat(captured_layers, dim=-1)
        w = int(verify_width)

        items: list[tuple[_DFlashSeqKV, int, int, int, list[int]]] = []
        feat_slices: list[torch.Tensor] = []
        pos_list: list[int] = []
        for idx, (seq, keep, acc_tokens) in enumerate(
            zip(seqs, retained_counts, accepted_input_tokens)
        ):
            keep = int(keep)
            if keep <= 0:
                continue
            state = self._seq_kv.get(int(seq.seq_id))
            if state is None:
                continue
            base_pos = int(seq.decode_input_position)
            row_start = idx * w
            feat_slices.append(concat_hidden[row_start : row_start + keep])
            pos_list.extend(range(base_pos, base_pos + keep))
            items.append((state, base_pos, keep, len(pos_list) - keep, acc_tokens))

        if not items:
            return

        if len(items) == 1:
            batch_feat = feat_slices[0]
        else:
            batch_feat = torch.cat(feat_slices, dim=0)
        pos_ids = torch.tensor(pos_list, dtype=torch.long, device=self.device)
        k_all, v_all = self.draft_model.project_context_features(batch_feat, pos_ids)
        num_layers = self.draft_model.num_hidden_layers
        num_kv_heads = self.draft_model.num_key_value_heads
        head_dim = self.draft_model.head_dim
        kv_dtype = k_all[0].dtype

        for state, base_pos, keep, offset, acc_tokens in items:
            needed = state.cached_len + keep + self.block_size
            state.ensure_capacity(
                needed,
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                dtype=kv_dtype,
                device=self.device,
            )
            start = state.cached_len
            end = start + keep
            for l in range(num_layers):
                state.k_layers[l][start:end].copy_(k_all[l][offset : offset + keep])
                state.v_layers[l][start:end].copy_(v_all[l][offset : offset + keep])
            state.cached_len = end
            if len(state.token_ids) == base_pos:
                state.token_ids.extend(acc_tokens)

    @torch.inference_mode()
    def propose(self, seqs: list[Sequence]) -> SpeculativeProposal | None:
        """Draft ``num_speculative_tokens`` per sequence in one batched DFlash pass."""
        if not seqs:
            return None
        block_size = self.block_size
        k_max = self.num_speculative_tokens
        drafts_batch: list[list[int]] = [[] for _ in seqs]
        confidences_batch: list[list[float]] = [[] for _ in seqs]

        eligible: list[tuple[int, _DFlashSeqKV, int, int, int]] = []
        for idx, seq in enumerate(seqs):
            remaining = int(seq.max_tokens) - int(seq.num_completion_tokens)
            state = self._seq_kv.get(int(seq.seq_id))
            if (
                remaining <= 1
                or seq.is_recompute_decode
                or state is None
                or not state.k_layers
            ):
                continue
            cur_tok = int(seq.decode_input_token)
            cur_pos = int(seq.decode_input_position)
            if state.cached_len > cur_pos:
                continue
            k_cap = min(k_max, remaining - 1, block_size - 1)
            if k_cap <= 0:
                continue
            state.ensure_capacity(
                state.cached_len + block_size,
                num_layers=self.draft_model.num_hidden_layers,
                num_kv_heads=self.draft_model.num_key_value_heads,
                head_dim=self.draft_model.head_dim,
                dtype=state.k_layers[0].dtype,
                device=self.device,
            )
            eligible.append((idx, state, cur_tok, cur_pos, k_cap))

        if not eligible:
            return None

        use_conf = (
            self.confidence_scheduler is not None and self.confidence_scheduler.enabled
        )
        selector = self.draft_model.candidate_selector
        if len(eligible) == 1:
            idx, state, cur_tok, cur_pos, k_cap = eligible[0]
            self._block_ids_buf[0] = cur_tok
            noise_pos = self._block_offsets + cur_pos
            noise_emb = self.embed_tokens(self._block_ids_buf)
            hidden = self.draft_model.draft_block(
                noise_emb,
                noise_pos,
                state.k_layers,
                state.v_layers,
                state.cached_len,
            )
            draft_hidden = hidden[1 : 1 + k_cap, :]
            draft_logits = F.linear(draft_hidden, self.lm_head.weight)
            if selector is not None:
                anchor = self._block_ids_buf[:1]
                path, confs = selector.select_greedy(
                    draft_hidden.unsqueeze(0),
                    draft_logits.unsqueeze(0),
                    anchor,
                    return_confidences=use_conf,
                )
                drafts_batch[idx] = [int(t) for t in path[0].tolist()]
                if use_conf and confs is not None:
                    confidences_batch[idx] = [float(c) for c in confs[0].tolist()]
            elif use_conf:
                top_k = min(8, int(draft_logits.shape[-1]))
                top_vals, top_idx = torch.topk(draft_logits, top_k, dim=-1)
                top_probs = torch.softmax(top_vals.float(), dim=-1)[..., 0]
                confidences_batch[idx] = [float(c) for c in top_probs.tolist()]
                drafts_batch[idx] = [int(t) for t in top_idx[..., 0].tolist()]
            else:
                drafts_batch[idx] = [int(t) for t in torch.argmax(draft_logits, dim=-1).tolist()]
        else:
            bsz = len(eligible)
            mask_id = self.draft_model.mask_token_id
            block_ids_host = torch.full((bsz, block_size), mask_id, dtype=torch.long)
            pos_rows_host = torch.empty((bsz, block_size), dtype=torch.long)
            offsets_cpu = torch.arange(block_size, dtype=torch.long)
            states: list[_DFlashSeqKV] = []
            for i, (_, state, cur_tok, cur_pos, _) in enumerate(eligible):
                block_ids_host[i, 0] = cur_tok
                pos_rows_host[i] = offsets_cpu + cur_pos
                states.append(state)
            block_ids = block_ids_host.to(device=self.device, non_blocking=True)
            pos_rows = pos_rows_host.to(device=self.device, non_blocking=True)
            noise_emb = self.embed_tokens(block_ids.view(-1))
            hidden_all = self.draft_model.draft_block_batch(
                noise_emb, pos_rows.view(-1), states
            ).view(bsz, block_size, -1)
            max_k_cap = max(item[4] for item in eligible)
            # Single batched LM-head projection for all active sequences.
            draft_hidden_3d = hidden_all[:, 1 : 1 + max_k_cap, :]
            draft_logits_batch = F.linear(
                draft_hidden_3d.reshape(bsz * max_k_cap, -1), self.lm_head.weight
            ).view(bsz, max_k_cap, -1)
            if selector is not None:
                anchors = block_ids[:, 0]
                path, confs = selector.select_greedy(
                    draft_hidden_3d,
                    draft_logits_batch,
                    anchors,
                    return_confidences=use_conf,
                )
                preds_all = path.tolist()
                confs_all = confs.tolist() if (use_conf and confs is not None) else None
                for i, (idx, _, _, _, k_cap) in enumerate(eligible):
                    drafts_batch[idx] = [int(t) for t in preds_all[i][:k_cap]]
                    if confs_all is not None:
                        confidences_batch[idx] = [float(c) for c in confs_all[i][:k_cap]]
            elif use_conf:
                top_k = min(8, int(draft_logits_batch.shape[-1]))
                top_vals, top_idx = torch.topk(draft_logits_batch, top_k, dim=-1)
                top_probs = torch.softmax(top_vals.float(), dim=-1)[..., 0]
                confs_all = top_probs.tolist()
                preds_all = top_idx[..., 0].tolist()
                for i, (idx, _, _, _, k_cap) in enumerate(eligible):
                    drafts_batch[idx] = [int(t) for t in preds_all[i][:k_cap]]
                    confidences_batch[idx] = [float(c) for c in confs_all[i][:k_cap]]
            else:
                preds_all = torch.argmax(draft_logits_batch, dim=-1).tolist()
                for i, (idx, _, _, _, k_cap) in enumerate(eligible):
                    drafts_batch[idx] = [int(t) for t in preds_all[i][:k_cap]]

        proposal = SpeculativeProposal(
            draft_tokens=drafts_batch,
            max_draft_tokens=k_max,
            draft_probs=None,
        )
        if self.confidence_scheduler is not None:
            proposal, _ = self.confidence_scheduler.schedule(proposal, confidences_batch)
            if not proposal.has_any_draft:
                return None
        return proposal

    def on_verify_commit(
        self,
        seqs: list[Sequence],
        outcomes: list[VerificationOutcome],
    ) -> None:
        del seqs, outcomes

    def on_sequence_finished(self, seq_id: int) -> None:
        state = self._seq_kv.pop(int(seq_id), None)
        if state is not None:
            if state.cached_len >= 64:
                self._prefix_cache.insert(state)
            state.k_layers.clear()
            state.v_layers.clear()

    def clear(self) -> None:
        self._seq_kv.clear()
        self._prefix_cache._entries.clear()
        self._prefix_cache._total_tokens = 0
