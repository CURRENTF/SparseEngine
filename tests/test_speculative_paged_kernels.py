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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dflash_grouped_conv_and_selector_match_independent_torch():
    from sparseengine.kernels.triton.speculative.dflash_ops import dflash_grouped_conv, selector_walk_triton

    torch.manual_seed(121)
    hidden = torch.randn(3, 5, 160, dtype=torch.bfloat16, device="cuda")
    base = torch.randn(3, 160, dtype=hidden.dtype, device=hidden.device)
    dynamic = torch.randn(3, 5, 2, 3, 10, dtype=hidden.dtype, device=hidden.device)[:, :, 1]
    expected = torch.empty_like(hidden)
    for pos in range(hidden.size(1)):
        result = torch.zeros_like(hidden[:, pos])
        for tap in range(min(pos + 1, base.size(0))):
            lagged = hidden[:, pos - tap]
            coefficient = dynamic[:, pos, tap].repeat_interleave(16, dim=-1)
            result = torch.addcmul(result + base[tap] * lagged, coefficient, lagged)
        expected[:, pos] = result
    actual = dflash_grouped_conv(hidden, dynamic, base, 16)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    batch, width, top_k = 3, 7, 5
    candidates = torch.randint(100, (batch, width, top_k))
    scores = torch.randn(batch, width, top_k, top_k) * 3
    scores[0, 0, 0, :2] = 15  # Ties choose the first candidate, as in torch.argmax.
    tokens, confidence = selector_walk_triton(candidates.cuda(), scores.cuda(), return_confidences=True)
    for row in range(batch):
        previous = 0
        for pos in range(width):
            logits = scores[row, pos, previous]
            previous = logits.argmax().item()
            assert tokens[row, pos].item() == candidates[row, pos, previous].item()
            torch.testing.assert_close(confidence[row, pos].cpu(), logits.softmax(0)[previous])


def _synthetic_dflash(device, variant):
    from sparseengine.engine.speculative.dflash import DFlashDraftModel

    cfg = {
        "hidden_size": 256,
        "intermediate_size": 384,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 96,
        "max_position_embeddings": 256,
        "dflash_config": {"block_size": 5, "mask_token_id": 95, "target_layer_ids": [0, 3]},
    }
    if variant == "dflash2":
        cfg["dflash_config"].update(conv_kernel_size=2, conv_group_size=32, selector_rank=16, selector_top_k=8)
    elif variant == "dspark":
        cfg["architectures"] = ["DSparkDraftModel"]
        cfg["dspark_config"] = {
            **cfg["dflash_config"], "markov_head_type": "vanilla", "markov_rank": 16,
            "enable_confidence_head": True, "sample_from_anchor": True,
        }
    model = DFlashDraftModel(cfg, device, torch.bfloat16)
    model.fuse_projections()
    return model


@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_fused_draft_kv_write_matches_layer_projection_and_partial_commit(ring):
    from types import SimpleNamespace

    from sparseengine.engine.cache_manager.draft_kv import RingDraftKVStore, SharedSlotDraftKVStore
    from sparseengine.engine.speculative.dflash import DFlashProposer

    device = torch.device("cuda:0")
    torch.manual_seed(91)
    model = _synthetic_dflash(device, "dflash")
    spec = model.kv_spec()
    make_store = lambda: RingDraftKVStore(spec, 4, 9) if ring else SharedSlotDraftKVStore(spec, 4)
    actual, expected = make_store(), make_store()
    target_slots = torch.arange(64, dtype=torch.int32, device=device).view(4, 16)
    manager = SimpleNamespace(
        device=device, config=SimpleNamespace(num_kvcache_slots=target_slots.numel()),
        buffer_req_to_token_slots=target_slots, seq_id_to_row={10: 2, 13: 1, 17: 0},
        row_seq_lens=[9, 5, 7, 0],
    )
    for store in (actual, expected):
        store.bind_to_cache_manager(manager)
        store.k_cache.zero_()
        store.v_cache.zero_()
    width = 5
    keeps = [1, 3, 5]
    seqs = [
        SimpleNamespace(seq_id=sid, decode_input_position=start)
        for sid, start in zip((10, 13, 17), (6, 2, 4))
    ]
    slots = [
        target_slots[manager.seq_id_to_row[seq.seq_id], seq.decode_input_position:seq.decode_input_position + keep]
        for seq, keep in zip(seqs, keeps)
    ]
    hidden = torch.randn((len(seqs) * width, model.fc.in_features), device=device, dtype=torch.bfloat16)
    indices = [row * width + col for row, keep in enumerate(keeps) for col in range(keep)]
    positions = torch.tensor(
        [seq.decode_input_position + col for seq, keep in zip(seqs, keeps) for col in range(keep)],
        device=device,
    )
    keys, values = model.project_context_features(hidden[indices], positions)
    expected.write_verify_committed_kv(seqs, keys, values, keeps, positions, slots if not ring else None)
    proposer = DFlashProposer(draft_model=model, store=actual, embed_tokens=None, lm_head=None,
                              num_speculative_tokens=4, device=device)
    proposer.ingest_verify_features(seqs, hidden, width, keeps, slots if not ring else None)
    torch.testing.assert_close(actual.k_cache, expected.k_cache, rtol=0.02, atol=0.016)
    torch.testing.assert_close(actual.v_cache, expected.v_cache, rtol=0, atol=0)
    if ring:
        assert actual.spans == expected.spans


@pytest.mark.parametrize("variant", ["dflash", "dflash2", "dspark"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_draft_graph_replays_match_eager_across_batch_buckets(variant):
    from types import SimpleNamespace

    from sparseengine.engine.cache_manager.draft_kv import RingDraftKVStore
    from sparseengine.engine.speculative.confidence_scheduler import ConfidenceScheduler
    from sparseengine.engine.speculative.dflash import DFlashProposer
    from sparseengine.engine.speculative.draft_graph_runner import DraftCudaGraphRunner
    from sparseengine.kernels.external.sgl.fa3 import sgl_fa3_device_support

    if not sgl_fa3_device_support(0)[0]:
        pytest.skip("requires paged FA3")
    device = torch.device("cuda:0")
    torch.manual_seed(53)
    model = _synthetic_dflash(device, variant)
    store = RingDraftKVStore(model.kv_spec(), 4, 16)
    store.bind_to_cache_manager(SimpleNamespace(device=device))
    proposer = DFlashProposer(
        draft_model=model, store=store, embed_tokens=torch.nn.Embedding(96, 256, device=device, dtype=torch.bfloat16),
        lm_head=torch.nn.Linear(256, 96, bias=False, device=device, dtype=torch.bfloat16),
        num_speculative_tokens=4, device=device,
        confidence_scheduler=ConfidenceScheduler(available_widths=(5,), enabled=True),
    )
    runner = DraftCudaGraphRunner(
        proposer, (1, 2, 4), graph_pool=torch.cuda.graph_pool_handle(), capture_stream=torch.cuda.Stream(device),
    )
    for count in (4, 2, 1):
        runner.capture(count)
    seqs = []
    for row, length in enumerate((3, 7, 16, 5)):
        start = 65 + row
        seq = SimpleNamespace(seq_id=row, decode_input_position=start + length, decode_input_token=7 + row)
        seqs.append(seq)
        positions = torch.arange(start, start + length, device=device)
        raw = torch.randn(length, model.fc.in_features, dtype=torch.bfloat16, device=device)
        keys, values = model.project_context_features(raw, positions)
        store.write_span(row, start, positions, keys, values, None)

    # Alternate captured sizes with nonzero ring starts and a padded real batch.
    for batch in (seqs[:3], seqs[-1:], seqs[1:3], seqs[:3]):
        anchors = torch.tensor([seq.decode_input_token for seq in batch], device=device)
        positions = torch.tensor([seq.decode_input_position for seq in batch], device=device)
        eager_view = store.prepare_draft_attention_view(batch, model.block_size)
        expected_tokens, expected_conf = proposer.run_draft_block(anchors, positions, eager_view, 4)
        tokens, conf = runner.run(batch)
        torch.testing.assert_close(tokens, expected_tokens, rtol=0, atol=0)
        if len(batch) not in runner.capture_sizes:
            # Compare floating-point outputs at the same GEMM shape. The padding
            # row can be a separate request because its attention stays isolated.
            eager_batch = [*batch, seqs[-1]]
            anchors = torch.tensor([seq.decode_input_token for seq in eager_batch], device=device)
            positions = torch.tensor([seq.decode_input_position for seq in eager_batch], device=device)
            eager_view = store.prepare_draft_attention_view(eager_batch, model.block_size)
            _, expected_conf = proposer.run_draft_block(anchors, positions, eager_view, 4)
            expected_conf = expected_conf[:len(batch)]
        torch.testing.assert_close(conf, expected_conf, rtol=0, atol=0)
