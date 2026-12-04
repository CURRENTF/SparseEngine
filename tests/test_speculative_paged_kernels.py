import pytest
import torch

from sparseengine.operators.draft_attention import prepare_draft_attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_paged_draft_attention_matches_noncausal_gqa_reference():
    from sparseengine.kernels.external.sgl.fa3 import sgl_fa3_device_support

    if not sgl_fa3_device_support(0)[0]:
        pytest.skip("requires paged FA3")
    torch.manual_seed(23)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    lengths = torch.tensor([17, 33, 24], dtype=torch.int32, device=device)
    slots = torch.randperm(99, device=device).int().view(3, 33)
    k, v = torch.randn(2, 99, 2, 128, device=device, dtype=dtype)
    q = torch.randn(3, 8, 8, 128, device=device, dtype=dtype)
    actual = prepare_draft_attention(device, dtype, 128)(q, k, v, slots, lengths)
    for row, length in enumerate(lengths.tolist()):
        ids = slots[row, :length].long()
        keys = k[ids].float().repeat_interleave(4, dim=1)
        values = v[ids].float().repeat_interleave(4, dim=1)
        scores = torch.einsum("whd,shd->whs", q[row].float(), keys) / 128 ** 0.5
        expected = torch.einsum("whs,shd->whd", scores.softmax(-1), values)
        torch.testing.assert_close(actual[row].float(), expected, rtol=0.01, atol=0.006)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_target_verify_matches_incremental_causal_prefill(monkeypatch):
    from sparseengine.engine.cache_manager.base import DecodeComputeView, ExplicitKVPayload, PagedDecodeViewMeta
    from sparseengine.kernels.external.sgl.fa3 import sgl_fa3_device_support
    from sparseengine.operators.decode_attention import DecodeAttentionOpSpec, SglFa3PagedDecodeAttentionProvider
    from sparseengine.utils.context import get_context

    if torch.cuda.get_device_capability(0) != (9, 0) or not sgl_fa3_device_support(0)[0]:
        pytest.skip("requires Hopper FA3")

    torch.manual_seed(71)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    width, dim = 4, 128
    prefix_lengths = (0, 11, 23)
    rows = torch.tensor([2, 0, 1], dtype=torch.int32, device=device)
    table = torch.randperm(81, device=device).int().view(3, 27)
    k, v = torch.randn(2, 81, 2, dim, dtype=dtype, device=device)
    queries = torch.randn(3, width, 8, dim, dtype=dtype, device=device)
    lengths = torch.tensor(prefix_lengths, dtype=torch.int32, device=device) + width
    view = DecodeComputeView(
        payload=ExplicitKVPayload(k, v),
        meta=PagedDecodeViewMeta(
            page_table=table,
            req_indices=rows,
            context_lens=lengths,
            page_counts=lengths,
            last_page_lens=torch.ones_like(lengths),
            page_size=1,
        ),
    )
    spec = DecodeAttentionOpSpec(
        num_query_heads=8, num_kv_heads=2, head_dim=dim,
        softmax_scale=dim ** -0.5, activation_dtype=dtype, max_batch_size=3,
    )
    provider = SglFa3PagedDecodeAttentionProvider()
    provider.prepare(spec, device_index=0)
    ctx = get_context()
    monkeypatch.setattr(ctx, "verify_width", width)
    cu_seqlens = torch.arange(len(prefix_lengths) + 1, dtype=torch.int32, device=device) * width
    monkeypatch.setattr(ctx, "cu_seqlens_q", cu_seqlens)
    actual = provider.run(spec, queries.flatten(0, 1), view).view_as(queries)
    for i, (row, prefix) in enumerate(zip(rows.tolist(), prefix_lengths)):
        for j in range(width):
            slots = table[row, :prefix + j + 1].long()
            keys = k[slots].float().repeat_interleave(4, dim=1)
            values = v[slots].float().repeat_interleave(4, dim=1)
            logits = torch.einsum("hd,shd->hs", queries[i, j].float(), keys) * spec.softmax_scale
            expected = torch.einsum("hs,shd->hd", logits.softmax(-1), values)
            torch.testing.assert_close(actual[i, j].float(), expected, rtol=.01, atol=.008)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sparse_verify_publication_preserves_padding_and_layer_mapping():
    from sparseengine.kernels.triton.sparse_decode_graph_metadata import publish_uniform_sparse_verify_graph_slots

    device = torch.device("cuda:0")
    layers = torch.tensor([1, 3], dtype=torch.int32, device=device)
    rows = torch.tensor([[0, 1, 2], [1, 2, 1], [0, 1, 2], [2, 0, 2]], dtype=torch.int32, device=device)
    lengths = torch.tensor([[5, 6, 5], [6, 9, 4], [5, 6, 5], [7, 5, 11]], dtype=torch.int32, device=device)
    active = torch.tensor([True, True, False], device=device)
    slots = torch.arange(4 * 3 * 4, dtype=torch.int32, device=device).view(4, 12)
    table = torch.full((2, 3, 12), -1, dtype=torch.int32, device=device)
    expected = table.cpu()
    for physical, layer in enumerate(layers.tolist()):
        for i in (0, 1):
            end = lengths[layer, i].item()
            expected[physical, rows[layer, i].item(), end - 4:end] = slots[layer, i * 4:i * 4 + 4].cpu()
    publish_uniform_sparse_verify_graph_slots(table, layers, slots, rows, lengths, active, 4)
    torch.testing.assert_close(table.cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_mtp_paged_latents_match_absorbed_attention():
    from types import SimpleNamespace
    from sparseengine.kernels.external.sgl.fa3 import SglFa3DecodeKernel, sgl_fa3_device_support
    from sparseengine.operators.mla_attention import MlaSglFa3Provider

    if torch.cuda.get_device_capability(0) != (9, 0) or not sgl_fa3_device_support(0)[0]:
        pytest.skip("requires Hopper MLA FA3")
    torch.manual_seed(39)
    device = torch.device("cuda:0")
    scale, rank = 192 ** -0.5, 512
    cache = torch.randn(64, 576, device=device, dtype=torch.bfloat16)
    q = torch.randn(2, 20, 576, device=device, dtype=torch.bfloat16)
    slots = torch.randperm(64, device=device).int().view(2, 32)
    rows = torch.tensor([1, 0], device=device, dtype=torch.int32)
    lengths = torch.tensor([21, 13], device=device, dtype=torch.int32)
    provider = SimpleNamespace(fa3=SglFa3DecodeKernel(device=device, max_batch_size=2, softmax_scale=scale))
    out = MlaSglFa3Provider.run_draft_latent(provider, q, cache, slots, rows, lengths, rank)
    for i, (row, length) in enumerate(zip(rows.tolist(), lengths.tolist())):
        keys = cache[slots[row, :length].long()].float()
        scores = q[i].float() @ keys.T * scale
        torch.testing.assert_close(out[i].float(), scores.softmax(-1) @ keys[:, :rank],
                                   rtol=.02, atol=.008)
