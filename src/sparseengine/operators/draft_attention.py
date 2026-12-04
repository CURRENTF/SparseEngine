"""Non-causal paged attention over committed context and a draft noise block."""
import torch
from torch.nn import functional as F


def prepare_draft_attention(device, dtype, head_dim):
    if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16) and head_dim <= 256:
        from sparseengine.kernels.external.sgl.fa3 import sgl_fa3_device_support

        supported, _ = sgl_fa3_device_support(device.index or 0)
        if supported:
            from sgl_kernel.flash_attn import flash_attn_with_kvcache

            def paged(q, k, v, table, lengths, cu_seqlens_q=None):
                query = q if cu_seqlens_q is None else q.flatten(0, 1)
                result = flash_attn_with_kvcache(
                    query, k.unsqueeze(1), v.unsqueeze(1), page_table=table,
                    cache_seqlens=lengths, causal=False, cu_seqlens_q=cu_seqlens_q,
                    max_seqlen_q=q.size(1) if cu_seqlens_q is not None else None,
                )
                return result.view_as(q)
            return paged
    return _torch_paged_attention


def _torch_paged_attention(q, k, v, table, lengths, cu_seqlens_q=None):
    cols = torch.arange(table.shape[1], device=q.device)
    valid = cols < lengths[:, None]
    slots = torch.where(valid, table, table[:, :1]).long()
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k[slots].transpose(1, 2), v[slots].transpose(1, 2),
        attn_mask=valid[:, None, None, :], enable_gqa=q.shape[2] != k.shape[1],
    ).transpose(1, 2)
