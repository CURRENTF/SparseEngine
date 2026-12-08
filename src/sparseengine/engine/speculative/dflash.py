# Adapted from SGLang (python/sglang/srt/models/dflash.py, Apache-2.0).
"""Parallel block-diffusion drafters conditioned on target hidden states."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file

from sparseengine.engine.cache_manager.draft_kv import DraftAttentionView, DraftKVSpec, DraftKVStore
from sparseengine.engine.speculative.dspark_heads import VanillaMarkovHead, DSparkConfidenceHead
from sparseengine.distributed.parallel_context import ParallelContext, ParallelGroup
from sparseengine.layers.linear import RowParallelLinear
from sparseengine.engine.speculative.sharded_verify import candidate_topk, sharded_argmax
from sparseengine.layers.rotary_embedding import _compute_rope_parameters
from sparseengine.engine.sequence import Sequence
from sparseengine.engine.speculative.confidence_scheduler import ConfidenceScheduler
from sparseengine.engine.speculative.protocol import (
    GpuSpeculativeProposal,
    DraftDistribution,
    VerificationOutcome,
)
from sparseengine.operators.draft_attention import prepare_draft_attention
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
        rope_scaling: dict | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.scaling = tuple((rope_scaling or {}).items()) or None
        self.register_buffer("inv_freq", None, persistent=False)
        self.ensure_fp32(device)

    def ensure_fp32(self, device: torch.device) -> None:
        freq, self.attention_factor = _compute_rope_parameters(self.head_dim, self.rope_theta, self.scaling)
        self.inv_freq = freq.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def forward(
        self,
        position_ids: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [L] -> cos, sin: [L, D]
        freqs = torch.outer(position_ids.float(), self.inv_freq.float())
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * self.attention_factor).to(dtype), (emb.sin() * self.attention_factor).to(dtype)


class _DFlashMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, group):
        super().__init__()
        local_size = intermediate_size // group.size
        self.gate_up_proj = nn.Linear(hidden_size, 2 * local_size, bias=False)
        self.down_proj = (
            RowParallelLinear(intermediate_size, hidden_size) if group.size > 1
            else nn.Linear(intermediate_size, hidden_size, bias=False)
        )

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class _DFlashAttention(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        group: ParallelGroup,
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
        self.o_proj = (
            RowParallelLinear(self.q_dim * group.size, hidden_size, bias=attention_bias)
            if group.size > 1 else nn.Linear(self.q_dim, hidden_size, bias=attention_bias)
        )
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
        view: DraftAttentionView,
        layer_idx: int,
        block_size: int,
        cos_noise: torch.Tensor,
        sin_noise: torch.Tensor,
        paged_attention,
    ) -> torch.Tensor:
        """Project all rows and attend to their paged context and noise slots in one batch."""
        bsz = view.kv_seqlens.shape[0]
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

        k_cache = view.k_cache[layer_idx]
        v_cache = view.v_cache[layer_idx]
        k_cache.index_copy_(0, view.write_slots, k_noise)
        v_cache.index_copy_(0, view.write_slots, v_noise)
        table, lengths = view.page_table, view.kv_seqlens
        if self.sliding_window is not None and table.shape[1] > self.sliding_window + block_size:
            limit = self.sliding_window + block_size
            starts = (lengths - limit).clamp_min(0)
            cols = starts[:, None] + torch.arange(limit, device=q.device)
            table = table.gather(1, cols.long())
            lengths = lengths.clamp_max(limit)
        attn_out = paged_attention(
            q.view(bsz, block_size, self.num_heads, self.head_dim), k_cache, v_cache, table, lengths,
            cu_seqlens_q=view.cu_seqlens_q,
        )
        return self.o_proj(attn_out.reshape(total_q, -1))


def _grouped_dynamic_convolve(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Two-tap causal grouped dynamic convolution matching DFlash2DraftModel."""
    if hidden.is_cuda:
        from sparseengine.kernels.triton.speculative.dflash_ops import dflash_grouped_conv

        return dflash_grouped_conv(hidden, dynamic, base, group_size)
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
        tp_group=None,
        vocab_start=0,
        noise=None, temperatures=None, greedy_mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Trace coherent greedy path across [B, K, V] logits conditioned on anchor_ids [B]."""
        k_top = min(self.top_k, int(logits.shape[-1]))
        if logits.is_cuda:
            unary, candidates = candidate_topk(logits, self.top_k, vocab_start, tp_group)
            k_top = candidates.size(-1)
        else:
            unary, candidates = torch.topk(logits, k_top, dim=-1, sorted=True)
        h_proj = self.hidden_projection(hidden)  # [B, K, R]
        if hidden.is_cuda:
            from sparseengine.kernels.triton.speculative.dflash_ops import selector_walk_triton

            previous_ids = torch.cat(
                (anchor_ids[:, None, None].expand(-1, 1, k_top), candidates[:, :-1]), dim=1,
            )
            pred = self.predecessor_codebook(previous_ids) * h_proj.unsqueeze(2)
            succ = self.successor_codebook(candidates)
            scores = torch.matmul(pred, succ.transpose(-1, -2)) + unary.unsqueeze(2)
            if noise is not None:
                tokens, confidence, q = selector_walk_triton(
                    candidates, scores, return_confidences=return_confidences,
                    uniforms=noise.uniforms(*candidates.shape[:2]), temperatures=temperatures, greedy_mask=greedy_mask,
                )
                return tokens, confidence, DraftDistribution(q, candidates)
            return selector_walk_triton(candidates, scores, return_confidences=return_confidences)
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
        group: ParallelGroup,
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
            group=group,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            attention_bias=attention_bias,
            sliding_window=sliding_window,
        )
        self.mlp = _DFlashMLP(hidden_size, intermediate_size, group)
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
        view: DraftAttentionView,
        layer_idx: int,
        block_size: int,
        cos_noise: torch.Tensor,
        sin_noise: torch.Tensor,
        paged_attention,
    ) -> torch.Tensor:
        bsz = view.kv_seqlens.shape[0]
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
            view,
            layer_idx,
            block_size,
            cos_noise,
            sin_noise,
            paged_attention=paged_attention,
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

    def __init__(self, cfg: dict[str, Any], device: torch.device, dtype: torch.dtype,
                 parallel_context: ParallelContext | None = None) -> None:
        super().__init__()
        self.tp_group = parallel_context.attn_tp if parallel_context else ParallelGroup(None, (0,), 0, 1)
        self.raw_config = dict(cfg)
        self._all_layers_kv_weight = None
        self._all_layers_k_norm_weight = None
        dspark = "DSparkDraftModel" in cfg.get("architectures", ())
        dflash_cfg = cfg.get("dspark_config") or cfg.get("dflash_config") or {}
        self.hidden_size = int(cfg["hidden_size"])
        self.intermediate_size = int(cfg["intermediate_size"])
        self.num_hidden_layers = int(cfg["num_hidden_layers"])
        self.num_attention_heads = int(cfg["num_attention_heads"])
        self.num_key_value_heads = int(cfg["num_key_value_heads"])
        tp = self.tp_group.size
        kv_heads = self.num_key_value_heads
        if self.num_attention_heads % tp or self.intermediate_size % tp:
            raise ValueError("Draft query heads and intermediate_size must be divisible by attention TP.")
        if min(tp, kv_heads) <= 0 or max(tp, kv_heads) % min(tp, kv_heads):
            raise ValueError("Draft KV heads must evenly shard or replicate over attention TP.")
        self.local_num_kv_heads = max(1, kv_heads // tp)
        self.head_dim = int(cfg.get("head_dim", self.hidden_size // self.num_attention_heads))
        self.rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.attention_bias = bool(cfg.get("attention_bias", False))
        self.is_dspark = bool(dspark)
        self.sample_from_anchor = (
            bool(dflash_cfg.get("sample_from_anchor", cfg.get("sample_from_anchor", True)))
            if dspark
            else False
        )
        self.block_size = int(dflash_cfg.get("block_size", cfg.get("block_size", 16)))
        if dspark and not self.sample_from_anchor:
            self.block_size += 1  # Non-anchor DSpark adds one leading anchor slot beyond gamma.
        self.mask_token_id = int(dflash_cfg["mask_token_id"])
        self.target_layer_ids = tuple(int(i) for i in dflash_cfg["target_layer_ids"])
        self.max_position_embeddings = int(cfg.get("max_position_embeddings", 40960))
        rope_params = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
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
                    group=self.tp_group,
                    num_attention_heads=self.num_attention_heads // tp,
                    num_key_value_heads=self.local_num_kv_heads,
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
        self.markov_head = None
        self.confidence_head = None
        if dspark:
            if dflash_cfg.get("markov_head_type") != "vanilla":
                raise ValueError("DSpark requires a vanilla Markov checkpoint.")
            rank = int(dflash_cfg["markov_rank"])
            self.markov_head = VanillaMarkovHead(self.vocab_size, rank)
            if dflash_cfg.get("enable_confidence_head"):
                self.confidence_head = DSparkConfidenceHead(
                    self.hidden_size, rank, dflash_cfg.get("confidence_head_with_markov", True)
                )
        self.rotary_emb = _DFlashRotaryEmbedding(
            self.head_dim,
            self.max_position_embeddings,
            rope_theta=rope_theta,
            rope_scaling=rope_params if rope_params.get("rope_type", "default") != "default" else None,
            device=device,
        )
        self.to(device=device, dtype=dtype)
        # Restore FP32 RoPE inverse frequencies after model dtype cast!
        self.rotary_emb.ensure_fp32(device)
        self.eval()

        self.paged_attention = prepare_draft_attention(device, dtype, self.head_dim)

        self._cu_q_block = torch.tensor(
            [0, self.block_size], dtype=torch.int32, device=device
        )
        self._cu_k_scratch = torch.zeros(2, dtype=torch.int32, device=device)

    def kv_spec(self):
        windows = {layer.self_attn.sliding_window for layer in self.layers}
        return DraftKVSpec(
            self.num_hidden_layers, self.local_num_kv_heads, self.head_dim, self.fc.weight.dtype,
            block_size=self.block_size, sliding_window=windows.pop() if len(windows) == 1 else None,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        device: torch.device,
        dtype: torch.dtype,
        parallel_context: ParallelContext | None = None,
    ) -> DFlashDraftModel:
        root = Path(model_dir)
        cfg_path = root / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"DFlash config.json not found in {root}.")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        model = cls(cfg, device=device, dtype=dtype, parallel_context=parallel_context)

        safetensors_files = sorted(root.glob("*.safetensors"))
        if not safetensors_files:
            raise FileNotFoundError(f"No .safetensors weight files found in {root}.")
        state_dict: dict[str, torch.Tensor] = {}
        for sf in safetensors_files:
            state_dict.update(load_file(str(sf), device="cpu"))

        # Official DFlash2 checkpoints store candidate_selector.*_codebook directly
        # without the nn.Embedding '.weight' suffix.
        for cb_name in ("predecessor_codebook", "successor_codebook"):
            src_key = f"candidate_selector.{cb_name}"
            dst_key = f"candidate_selector.{cb_name}.weight"
            if src_key in state_dict and dst_key not in state_dict:
                state_dict[dst_key] = state_dict.pop(src_key)

        group = model.tp_group
        kv_parts = min(group.size, model.num_key_value_heads)
        kv_rank = group.rank // (group.size // kv_parts)
        for idx in range(model.num_hidden_layers):
            prefix = f"layers.{idx}."
            for proj, parts, rank in (("q_proj", group.size, group.rank),
                                      ("k_proj", kv_parts, kv_rank), ("v_proj", kv_parts, kv_rank)):
                for suffix in ("weight", "bias") if model.attention_bias else ("weight",):
                    key = f"{prefix}self_attn.{proj}.{suffix}"
                    state_dict[key] = state_dict[key].chunk(parts, dim=0)[rank]
            for name in ("self_attn.o_proj", "mlp.down_proj"):
                key = f"{prefix}{name}.weight"
                state_dict[key] = state_dict[key].chunk(group.size, dim=1)[group.rank]
            gate, up = (
                state_dict.pop(f"{prefix}mlp.{name}_proj.weight").chunk(group.size, dim=0)[group.rank]
                for name in ("gate", "up")
            )
            state_dict[f"{prefix}mlp.gate_up_proj.weight"] = torch.cat((gate, up))
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            raise RuntimeError(
                f"DFlash checkpoint {root} is missing required weights: {missing[:10]}."
            )
        if unexpected:
            raise RuntimeError(f"Unexpected draft checkpoint weights in {root}: {unexpected[:10]}.")
        model.rotary_emb.ensure_fp32(device)
        model.fuse_projections()
        logger.info(
            "Loaded DFlash draft model from {}: layers={} block_size={} target_layers={} mask_token_id={} attention={}",
            root,
            model.num_hidden_layers,
            model.block_size,
            list(model.target_layer_ids),
            model.mask_token_id,
            model.paged_attention.__name__,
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
                fa3_kernel=None,
                cu_q=cu_q,
                cu_k=self._cu_k_scratch,
            )
        return self.norm(hidden)

    def fuse_projections(self) -> None:
        """Fuse QKV/KV and Gate+Up weights per layer to halve GEMM launch overhead."""
        for layer in self.layers:
            layer.self_attn.fuse_weights()
        if all(layer.self_attn._kv_weight is not None for layer in self.layers):
            self._all_layers_kv_weight = torch.cat(
                [layer.self_attn._kv_weight for layer in self.layers], dim=0,
            )
            for layer, weight in zip(self.layers, self._all_layers_kv_weight.chunk(len(self.layers)), strict=True):
                layer.self_attn._kv_weight = weight
            self._all_layers_k_norm_weight = torch.stack(
                [layer.self_attn.k_norm.weight.detach() for layer in self.layers],
            )

    @torch.inference_mode()
    def draft_block_batch(
        self,
        noise_embeddings: torch.Tensor,
        noise_position_ids: torch.Tensor,
        view: DraftAttentionView,
    ) -> torch.Tensor:
        """Batched 5-layer block diffusion for [B * block_size, H] -> [B * block_size, H]."""
        hidden = noise_embeddings
        block_size = self.block_size
        cos_noise, sin_noise = self.rotary_emb(noise_position_ids, dtype=hidden.dtype)
        for idx, layer in enumerate(self.layers):
            hidden = layer.forward_batch(
                hidden, view, idx, block_size, cos_noise, sin_noise, paged_attention=self.paged_attention,
            )
        return self.norm(hidden)


class DFlashProposer:
    """Lossless parallel block-diffusion proposer with DSpark confidence scheduling."""

    name = "dflash"

    def __init__(
        self,
        *,
        draft_model: DFlashDraftModel,
        store: DraftKVStore,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        num_speculative_tokens: int,
        confidence_scheduler: ConfidenceScheduler | None = None,
        seed: int = 0,
        device: torch.device,
    ) -> None:
        self.draft_model = draft_model
        self.embed_tokens = embed_tokens
        self.local_logits = getattr(lm_head, "forward_local_logits", lm_head)
        self.vocab_start = getattr(lm_head, "vocab_start_idx", 0)
        if draft_model.markov_head is not None:
            draft_model.markov_head.configure_tp_shard(
                self.vocab_start, self.vocab_start + lm_head.weight.size(0), draft_model.tp_group,
            )
        self.device = device
        self.block_size = int(draft_model.block_size)
        max_draft_tokens = (
            self.block_size
            if getattr(draft_model, "sample_from_anchor", False)
            else self.block_size - 1
        )
        self.num_speculative_tokens = min(
            int(num_speculative_tokens), max_draft_tokens
        )
        self.confidence_scheduler = confidence_scheduler
        if confidence_scheduler is not None and confidence_scheduler.enabled:
            confidence_scheduler.prepare_device(device)
        self.store = store
        self._counts_host = torch.empty(
            store.max_batch_size, dtype=torch.int32, device="cpu", pin_memory=device.type == "cuda",
        )
        from sparseengine.engine.speculative.rng import DraftNoise
        self.noise = DraftNoise(seed, device)
        self.graph_runner = None
        self.feedback = None
        self.confidence_members = None
        self._block_offsets = torch.arange(
            self.block_size, dtype=torch.long, device=device
        )

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return self.draft_model.target_layer_ids

    @torch.inference_mode()
    def ingest_features(self, seqs, captured_layers, offsets, starts, target_slots):
        for i, seq in enumerate(seqs):
            lo, hi = offsets[i:i + 2]
            start = starts[i]
            # Project only retained ring history, and bound the temporary tap concatenation.
            skip = max(0, hi - lo - self.store.window_size) if self.store.window_size else 0
            for offset in range(skip, hi - lo, 4096):
                length = min(4096, hi - lo - offset)
                part = slice(lo + offset, lo + offset + length)
                positions = torch.arange(start + offset, start + offset + length, device=self.device)
                features = torch.cat([layer[part] for layer in captured_layers], dim=-1)
                keys, values = self.draft_model.project_context_features(features, positions)
                slots = target_slots[part] if target_slots is not None else None
                self.store.write_span(seq.seq_id, start + offset, positions, keys, values, slots)

    @torch.inference_mode()
    def ingest_verify_features(self, seqs, captured, verify_width, retained_counts, committed_slots):
        hidden = captured if isinstance(captured, torch.Tensor) else torch.cat(captured, dim=-1)
        model = self.draft_model
        if hidden.is_cuda and model._all_layers_kv_weight is not None:
            self.write_verify_features(hidden, *self.store.prepare_verify_write_slots(seqs, retained_counts, verify_width))
            return
        indices = [i * verify_width + j for i, n in enumerate(retained_counts) for j in range(n)]
        positions = torch.tensor(
            [seq.decode_input_position + j for seq, n in zip(seqs, retained_counts) for j in range(n)],
            dtype=torch.long, device=self.device,
        )
        keys, values = self.draft_model.project_context_features(hidden[indices], positions)
        self.store.write_verify_committed_kv(seqs, keys, values, retained_counts, positions, committed_slots)

    @torch.inference_mode()
    def write_verify_features(self, hidden, positions, slots, counts):
        from sparseengine.kernels.triton.speculative.draft_kv_write import fused_draft_kv_write

        model = self.draft_model
        projected = model.hidden_norm(model.fc(hidden))
        kv = F.linear(projected, model._all_layers_kv_weight)
        fused_draft_kv_write(
            kv, model._all_layers_k_norm_weight, model.rotary_emb.inv_freq,
            positions, slots, counts, self.store.k_cache, self.store.v_cache,
            eps=model.rms_norm_eps, rope_scale=model.rotary_emb.attention_factor,
        )

    def _eligible_drafts(self, seqs, draft_budgets):
        k_max = self.num_speculative_tokens
        eligible = []
        for idx, seq in enumerate(seqs):
            count = min(k_max, seq.max_tokens - seq.num_completion_tokens - 1)
            if draft_budgets is not None:
                count = min(count, draft_budgets[idx])
            if count > 0 and not seq.is_recompute_decode and self.store.has_context(seq.seq_id):
                eligible.append((idx, seq, count))
        return eligible

    @torch.inference_mode()
    def propose(self, seqs: list[Sequence], *, draft_budgets=None, max_allowed_width=None) -> GpuSpeculativeProposal | None:
        eligible = self._eligible_drafts(seqs, draft_budgets)
        if not eligible:
            return None
        batch = [seq for _, seq, _ in eligible]
        members = tuple(s.seq_id for s in seqs)
        if self.confidence_scheduler is not None and self.confidence_members != members:
            self.confidence_scheduler.reset_device_decision()
            self.confidence_members = members
        if self.graph_runner is None:
            anchors = torch.tensor([seq.decode_input_token for seq in batch], device=self.device)
            positions = torch.tensor([seq.decode_input_position for seq in batch], device=self.device)
            if self.feedback is None:
                view = self.store.prepare_draft_attention_view(batch, self.block_size)
            else:
                anchors, positions = self.feedback.anchors, self.feedback.positions
                view = self.store.prepare_future_attention_view(batch, self.block_size, self.feedback)
            temperatures = torch.tensor([s.temperature for s in batch], device=self.device, dtype=torch.float32)
            tokens, confidences, distribution = self.sample_draft_block(
                anchors, positions, view, self.num_speculative_tokens, temperatures, temperatures <= 1e-10,
            )
        else:
            result = self.graph_runner.run(batch, self.feedback) if self.feedback is not None else self.graph_runner.run(batch)
            tokens, anchors, positions = result.tokens, result.anchors, result.positions
            confidences = result.confidences
            distribution = result.distribution
        counts = [0] * len(seqs)
        for row, _, count in eligible:
            counts[row] = count
        if len(eligible) != len(seqs):
            rows = torch.tensor([i for i, _, _ in eligible], dtype=torch.long, device=self.device)
            tokens = tokens.new_zeros((len(seqs), tokens.size(1))).index_copy_(0, rows, tokens)
            if distribution is not None:
                def expand(t):
                    return t.new_zeros((len(seqs), *t.shape[1:])).index_copy_(0, rows, t)
                distribution = DraftDistribution(
                    expand(distribution.values), expand(distribution.ids) if distribution.ids is not None else None,
                )
            if confidences is not None:
                confidences = confidences.new_zeros((len(seqs), confidences.size(1))).index_copy_(0, rows, confidences)
            anchors = torch.tensor([seq.decode_input_token for seq in seqs], device=self.device)
            positions = torch.tensor([seq.decode_input_position for seq in seqs], device=self.device)
        allocator = getattr(self.store.manager, "_step_host_allocator", None)
        host = self._counts_host[:len(counts)]
        if allocator is not None:
            host = allocator.acquire_pinned_host(tuple(host.shape), host.dtype)
        host.numpy()[:] = counts
        counts_gpu = host.to(self.device, non_blocking=host.is_pinned())
        width = self.num_speculative_tokens + 1 if max_allowed_width is None else max_allowed_width
        if self.confidence_scheduler is not None:
            counts_gpu, width = self.confidence_scheduler.schedule_gpu(
                counts_gpu, confidences, self.num_speculative_tokens, max_allowed_width=max_allowed_width,
                lagged=self.device.type == "cuda",
                use_retired_decision=allocator is not None or self.draft_model.tp_group.size > 1,
            )
            if width == 0:
                return None
        return GpuSpeculativeProposal(tokens, counts_gpu, anchors, positions, width, distribution,
                                      self.feedback.shortfall if self.feedback is not None else None)

    @torch.inference_mode()
    def run_draft_block(self, anchors, positions, view, count):
        tokens, conf, _ = self.sample_draft_block(anchors, positions, view, count)
        return tokens, conf

    @torch.inference_mode()
    def sample_draft_block(self, anchors, positions, view, count, temperatures=None, greedy_mask=None):
        size = anchors.numel()
        ids = torch.full((size, self.block_size), self.draft_model.mask_token_id, device=self.device)
        ids[:, 0] = anchors
        hidden = self.draft_model.draft_block_batch(
            self.embed_tokens(ids.flatten()), (positions[:, None] + self._block_offsets).flatten(), view,
        ).reshape(size, self.block_size, -1)
        start_col = 0 if self.draft_model.sample_from_anchor else 1
        draft_hidden = hidden[:, start_col : start_col + count]
        logits = self.local_logits(draft_hidden)
        use_conf = self.confidence_scheduler is not None and self.confidence_scheduler.enabled
        model = self.draft_model
        if model.markov_head is not None:
            distribution = None
            if temperatures is None:
                tokens, predecessors = model.markov_head(logits, anchors)
            else:
                steps = torch.where(greedy_mask, 0.0, temperatures)
                tokens, predecessors, local_logits = model.markov_head(logits, anchors, steps, self.noise)
                distribution = DraftDistribution(local_logits)
                self.noise.offset.add_(1)
            confidence = (
                model.confidence_head(draft_hidden, predecessors)
                if use_conf and model.confidence_head is not None else None
            )
            return tokens, confidence, distribution
        if model.candidate_selector is not None:
            result = model.candidate_selector.select_greedy(
                draft_hidden, logits, anchors, return_confidences=use_conf,
                tp_group=model.tp_group, vocab_start=self.vocab_start,
                noise=self.noise if temperatures is not None else None, temperatures=temperatures, greedy_mask=greedy_mask,
            )
            if temperatures is not None:
                self.noise.offset.add_(1)
                return result
            return *result, None
        if use_conf:
            if logits.is_cuda:
                values, indices = candidate_topk(logits, 8, self.vocab_start, model.tp_group)
            else:
                values, indices = logits.topk(min(8, logits.shape[-1]), dim=-1)
            return indices[..., 0], values.float().softmax(-1)[..., 0], None
        return sharded_argmax(logits, self.vocab_start, model.tp_group), None, None

    def on_verify_commit(
        self,
        seqs: list[Sequence],
        outcomes: list[VerificationOutcome],
    ) -> None:
        del seqs, outcomes

    def on_sequence_finished(self, seq_id: int) -> None:
        pass  # RuntimeState owns physical cache lifecycle.
