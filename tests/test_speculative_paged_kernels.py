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
        result = runner.run(batch)
        tokens, conf = result.tokens, result.confidences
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


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_speculative_sampling_matches_exact_target_distribution(explicit, record_property):
    from sparseengine.engine.sequence import Sequence
    from sparseengine.engine.speculative.protocol import SpeculativeProposal
    from sparseengine.engine.speculative.rejection_sampler import (
        target_probabilities_1d,
        verify_speculative_batch,
    )
    from sparseengine.sampling_params import SamplingParams

    trials, greedy_rows = 12000, 19
    raw = torch.tensor([2.1, 1.4, .7, -.2, -1.0, .3, -1.3, -1.6])
    options = dict(temperature=.8, top_p=.94, top_k=5)
    target = target_probabilities_1d(raw, **options)
    seq = Sequence([0, 1], SamplingParams(**options, max_tokens=16, ignore_eos=True))
    greedy = Sequence([0, 1], SamplingParams(temperature=0, max_tokens=16, ignore_eos=True))
    seqs = [seq] * trials + [greedy] * greedy_rows
    # A tied greedy row must still produce the first argmax in the mixed batch.
    logits = raw.cuda().view(1, 1, -1).expand(len(seqs), 2, -1).clone()
    logits[trials:, :, 1] = logits[trials:, :, 0]
    q = torch.tensor([[.10, .35, .24, .09, .05, .05, .07, .05]])
    drafts = [[1]] * len(seqs)
    if explicit:
        gen = torch.Generator().manual_seed(1239)
        candidates = torch.multinomial(q[0], len(seqs), replacement=True, generator=gen)
        drafts = candidates[:, None].tolist()
    proposal = SpeculativeProposal(drafts, max_draft_tokens=1, draft_probs=[q] * len(seqs) if explicit else None)
    outcomes = verify_speculative_batch(
        seqs, logits, proposal, generator=torch.Generator(device="cuda").manual_seed(88),
    )
    emitted = torch.tensor([out.emitted_tokens[0] for out in outcomes])
    counts = emitted[:trials].bincount(minlength=raw.numel())
    tv = 0.5 * (counts / trials - target).abs().sum().item()
    record_property("total_variation", tv)
    assert tv < 0.02, f"first-token total variation {tv:.5f}"
    assert torch.equal(emitted[trials:], torch.zeros_like(emitted[trials:]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_speculative_filters_match_reference_without_host_sync():
    from sparseengine.engine.sequence import Sequence
    from sparseengine.engine.speculative.gpu_rejection_sampling import SamplingFacts, _target_distributions
    from sparseengine.engine.speculative.rejection_sampler import target_probabilities_1d
    from sparseengine.sampling_params import SamplingParams

    device = torch.device("cuda:0")
    logits = torch.tensor(
        [[2.4, 1.3, 0.2, -1.1], [2.1, 1.4, 0.6, -0.5], [1.8, 0.9, 0.1, -0.8]],
        dtype=torch.float32,
        device=device,
    )
    options = [(2, 1.0), (0, 0.85), (3, 0.9)]
    seqs = [
        Sequence([0], SamplingParams(temperature=1.0, top_k=k, top_p=p))
        for k, p in options
    ]
    facts = SamplingFacts.inspect(seqs, logits.size(-1), None)
    probs = _target_distributions(seqs, logits[:, None], facts).squeeze(1)
    expected = torch.stack([
        target_probabilities_1d(row, temperature=1.0, top_k=k, top_p=p)
        for row, (k, p) in zip(logits, options, strict=True)
    ])
    torch.testing.assert_close(probs, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("vocab", [4096, 65536])
def test_target_distributions_match_fp64_reference(vocab):
    from sparseengine.engine.sequence import Sequence
    from sparseengine.engine.speculative.gpu_rejection_sampling import SamplingFacts, _target_distributions
    from sparseengine.sampling_params import SamplingParams

    settings = [(0., 0, 1.), (.7, 20, 1.), (.7, 0, .9), (.7, 40, .9), (1e-4, 0, 1.)]
    seqs = [Sequence([0], SamplingParams(temperature=t, top_k=k, top_p=p)) for t, k, p in settings]
    logits = torch.randn(len(seqs), 2, vocab, generator=torch.Generator().manual_seed(83))
    logits[-1, :, 7] = 1e4
    logits[-1, :, 9] = 1e4
    cuda_logits = logits.cuda()
    actual = _target_distributions(seqs, cuda_logits, SamplingFacts.inspect(seqs, vocab, None))
    torch.testing.assert_close(actual.sum(-1), torch.ones_like(actual[..., 0]), rtol=0, atol=1e-5)
    assert torch.isfinite(actual).all()

    for actual_row, row, (temp, k, p) in zip(actual, logits.double(), settings, strict=True):
        if temp == 0:
            expected = torch.zeros_like(row).scatter_(1, row.argmax(-1, keepdim=True), 1.)
        else:
            values, ids = row.sort(descending=True)
            if k:
                values[:, k:] = -torch.inf
            probs = (values / temp).softmax(-1)
            if p < 1:
                prefix = torch.nn.functional.pad(probs.cumsum(-1)[:, :-1], (1, 0))
                probs.masked_fill_(prefix >= p, 0.)
                probs /= probs.sum(-1, keepdim=True)
            expected = torch.zeros_like(probs).scatter_(1, ids, probs)
        torch.testing.assert_close(actual_row.cpu().double(), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ring_verify_slots_can_be_queued_without_host_synchronization():
    from types import SimpleNamespace

    from sparseengine.engine.cache_manager.draft_kv import DraftKVSpec, RingDraftKVStore

    store = RingDraftKVStore(DraftKVSpec(1, 1, 1, torch.float32, block_size=4), 2, 4)
    store.bind_to_cache_manager(SimpleNamespace(device=torch.device("cuda")))
    positions = torch.tensor([[0, 1], [10, 11]], dtype=torch.int32, device="cuda")
    counts = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
    seqs = [SimpleNamespace(seq_id=13), SimpleNamespace(seq_id=19)]
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        slots = store.device_verify_slots(seqs, positions, counts)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    rows = list(reversed(store.free_rows))
    expected = 1 + torch.tensor(rows)[:, None] * store.ring_cap + positions.cpu()
    torch.testing.assert_close(slots.cpu().long(), expected.long())
    assert not store.rows


@pytest.mark.parametrize("sparse_method", ["", "snapkv"], ids=["shared", "ring"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_speculative_steady_state_does_not_allocate_pinned_host_memory(tmp_path, monkeypatch, sparse_method):
    import json
    import socket
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config

    from sparseengine import LLM, SamplingParams
    from sparseengine.engine.async_scheduling.execution import AsyncExecution
    from sparseengine.kernels.external.sgl.fa3 import sgl_fa3_device_support

    if not sgl_fa3_device_support(0)[0]:
        pytest.skip("requires paged FA3")
    target_path, draft_path = tmp_path / "target", tmp_path / "draft"
    draft_path.mkdir()
    draft = _synthetic_dflash(torch.device("cpu"), "dflash")
    config = draft.raw_config
    config.update(architectures=["DFlashDraftModel"])
    config["dflash_config"]["target_layer_ids"] = [0, 1]
    (draft_path / "config.json").write_text(json.dumps(config))
    weights = dict(draft.state_dict())
    for layer in range(draft.num_hidden_layers):
        prefix = f"layers.{layer}.mlp."
        gate, up = weights.pop(prefix + "gate_up_proj.weight").chunk(2)
        weights[prefix + "gate_proj.weight"] = gate.clone()
        weights[prefix + "up_proj.weight"] = up.clone()
    save_file(weights, str(draft_path / "model.safetensors"))
    target_config = Qwen3Config(
        vocab_size=96, hidden_size=256, intermediate_size=384, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=128, max_position_embeddings=256,
        eos_token_id=95, dtype="bfloat16",
    )
    target_config.save_pretrained(target_path)
    override = tmp_path / "tiny.json"
    override.write_text(json.dumps({
        field: getattr(target_config, field)
        for field in ("num_hidden_layers", "hidden_size", "intermediate_size")
    }))
    tokenizer = Tokenizer(WordLevel({str(i): i for i in range(96)}, unk_token="0"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0", eos_token="95").save_pretrained(target_path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("SPARSEENGINE_MASTER_PORT", str(port))

    engine = LLM(
        str(target_path), tiny_random=True, tiny_random_config=str(override), speculative_method="auto",
        speculative_draft_model=str(draft_path), async_scheduling=True, async_max_inflight=2,
        enable_prefix_caching=False, sparse_method=sparse_method,
        max_model_len=192, max_num_batched_tokens=192, max_decoding_seqs=1, max_num_seqs_in_batch=1,
        max_num_seqs_in_gpu=1, speculative_max_batch_size=1, gpu_memory_utilization=0.05,
        decode_graph=True, decode_graph_capture_sizes=[1],
    )
    try:
        engine.admit_request([7, 8, 9, 10], SamplingParams(
            temperature=0., max_tokens=160, eos_token_ids=(94, 95),
        ))
        submit = AsyncExecution.submit_speculative
        submissions = []

        def guarded_submit(self, *args):
            previous = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                result = submit(self, *args)
            finally:
                torch.cuda.set_sync_debug_mode(previous)
            submissions.append(result)
            return result

        monkeypatch.setattr(AsyncExecution, "submit_speculative", guarded_submit)
        engine.step()  # prefill
        engine.step()
        overlap = engine._async_scheduler
        execution = engine.model_runner._async_execution
        predecessor = overlap.pending[0]
        verify = engine.model_runner.verify_graph_runner
        original = verify.run
        free_before = engine.model_runner.cache_manager.num_free_slots

        def fail_after_reservation(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("injected successor failure")

        with monkeypatch.context() as failure:
            failure.setattr(verify, "run", fail_after_reservation)
            with pytest.raises(RuntimeError, match="injected successor failure"):
                engine.step()
        assert list(overlap.pending) == [predecessor]
        assert list(execution.results) == [predecessor.ticket]
        assert engine.model_runner.cache_manager.num_free_slots == free_before
        engine.step()  # warm both in-flight staging buffers
        engine.step()  # the failed ticket's uploads have now retired
        assert submissions
        submissions.clear()
        pinned_allocations = []

        def count_pinned(factory):
            def call(*args, **kwargs):
                if kwargs.get("pin_memory"):
                    pinned_allocations.append(factory.__name__)
                return factory(*args, **kwargs)
            return call

        for name in ("empty", "empty_like", "tensor"):
            monkeypatch.setattr(torch, name, count_pinned(getattr(torch, name)))
        for _ in range(16):
            finished, emitted = engine.step()
            assert not finished and emitted < 0
        assert len(submissions) == 16 and all(submissions)
        assert pinned_allocations == []
    finally:
        engine.exit()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_verify_penalties_match_incremental_torch_with_eos_and_logprobs():
    from sparseengine.engine.sequence import Sequence
    from sparseengine.engine.speculative.gpu_rejection_sampling import _apply_penalties
    from sparseengine.engine.speculative.protocol import SpeculativeProposal
    from sparseengine.engine.speculative.rejection_sampler import _apply_penalties_1d, verify_speculative_batch
    from sparseengine.sampling_params import SamplingParams

    torch.manual_seed(134)
    seqs = [
        Sequence([8, 7], SamplingParams(
            temperature=0, presence_penalty=1.2, repetition_penalty=1.5, eos_token_ids=(5,), logprobs=2,
        )),
        Sequence([2, 3, 4], SamplingParams(
            temperature=0, presence_penalty=.6, repetition_penalty=1.2, max_tokens=2, logprobs=0,
        )),
    ]
    for seq in seqs:
        seq.append_token(3)
    drafts = [[2, 5, 6], [7, 0]]
    draft_tensor = torch.tensor([[2, 5, 6], [7, 0, -1]], device="cuda")
    logits = torch.randn(2, 4, 31) * .25
    # Accept two candidates before EOS in row 0. Row 1 has one slot left.
    logits[0, 0, 2], logits[0, 1, 5], logits[1, 0, 3] = 12, 12, 12
    target = torch.empty_like(logits)
    for row, seq in enumerate(seqs):
        presence = set(seq._presence_penalty_tokens.seen)
        repetition = set(seq._repetition_penalty_tokens.seen)
        for step in range(logits.size(1)):
            target[row, step] = _apply_penalties_1d(
                logits[row, step], presence_penalty=seq.presence_penalty,
                repetition_penalty=seq.repetition_penalty,
                presence_seen=presence, repetition_seen=repetition,
            )
            if step < len(drafts[row]):
                presence.add(drafts[row][step])
                repetition.add(drafts[row][step])
    actual = _apply_penalties(seqs, logits.cuda(), draft_tensor)
    torch.testing.assert_close(actual.cpu(), target, rtol=1e-6, atol=1e-6)
    proposal = SpeculativeProposal(drafts, max_draft_tokens=3)
    cpu = verify_speculative_batch(seqs, logits, proposal)
    gpu = verify_speculative_batch(seqs, logits.cuda(), proposal)
    for found, expected in zip(gpu, cpu, strict=True):
        assert found.emitted_tokens == expected.emitted_tokens
        assert found.accepted_draft_tokens == expected.accepted_draft_tokens
        assert found.retained_kv_slots == expected.retained_kv_slots
        assert found.token_logprobs == pytest.approx(expected.token_logprobs, abs=1e-6)
        for actual_top, expected_top in zip(found.top_logprobs, expected.top_logprobs, strict=True):
            if expected_top is None:
                assert actual_top is None
            else:
                assert actual_top == pytest.approx(expected_top, abs=1e-6)


def _check_vocab_parallel_heads(rank, rendezvous):
    import torch.distributed as dist
    from sparseengine.distributed.parallel_context import ParallelGroup
    from sparseengine.engine.speculative.dspark_heads import VanillaMarkovHead
    from sparseengine.engine.speculative.sharded_verify import candidate_topk, sharded_argmax

    torch.cuda.set_device(rank)
    from datetime import timedelta
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=rendezvous,
                            device_id=torch.device("cuda", rank), timeout=timedelta(seconds=60))
    try:
        device = torch.device("cuda", rank)
        group = ParallelGroup(dist.group.WORLD, (0, 1), rank, 2)
        torch.manual_seed(389)
        logits = torch.randn(3, 4, 4096, device=device)
        start = rank * 2048
        shard = logits[..., start:start + 2048].contiguous()
        vals, ids = candidate_topk(shard, 7, start, group)
        ref_vals, ref_ids = logits.topk(7)
        torch.testing.assert_close(vals, ref_vals, rtol=0, atol=0)
        torch.testing.assert_close(ids, ref_ids)

        # The last positions in K can tie across both vocabulary shards.
        tied = torch.full_like(shard, -1.)
        tied[..., ::128] = 1.
        tied_values, tied_ids = candidate_topk(tied, 23, start, group)
        torch.testing.assert_close(tied_values, torch.ones_like(tied_values))
        assert ((0 <= tied_ids) & (tied_ids < logits.size(-1)) & (tied_ids % 128 == 0)).all()
        assert tied_ids.sort(dim=-1).values.diff(dim=-1).ne(0).all()
        for result in (tied_values, tied_ids):
            gathered = [torch.empty_like(result) for _ in range(group.size)]
            dist.all_gather(gathered, result)
            torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)

        markov = VanillaMarkovHead(4096, 8).to(device)
        anchors = torch.tensor([9, 504, 3201], device=device)
        ref_tokens, ref_embeddings = markov(logits, anchors)
        markov.configure_tp_shard(start, start + 2048, group)
        tokens, embeddings = markov(shard, anchors)
        torch.testing.assert_close(tokens, ref_tokens)
        torch.testing.assert_close(embeddings, ref_embeddings)

        # Equal maxima in different shards, signed zeros, and an invalid score.
        logits[0, 0].fill_(-torch.inf)
        logits[0, 0, 26] = -0.0
        logits[0, 0, 3091] = 0.0
        logits[0, 0, 2] = torch.nan
        shard.copy_(logits[..., start:start + 2048])
        expected = logits.nan_to_num(nan=-torch.inf).argmax(-1)
        graph = torch.cuda.CUDAGraph()
        sharded_argmax(shard, start, group)
        with torch.cuda.graph(graph):
            result = sharded_argmax(shard, start, group)
        graph.replay()
        try:
            torch.testing.assert_close(result, expected)
        finally:
            graph.reset()  # Release captured NCCL work before destroying the communicator.
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_tp_vocab_heads_match_unsharded_logits_and_graph_replay(tmp_path):
    torch.multiprocessing.spawn(
        _check_vocab_parallel_heads, args=((tmp_path / "nccl").as_uri(),), nprocs=2,
    )


def _check_sampled_chain_distribution(rank, world, rendezvous, result_file, bounded, draft_kind):
    import json
    from datetime import timedelta
    from pathlib import Path
    import torch.distributed as dist
    from sparseengine.distributed.parallel_context import ParallelGroup
    from sparseengine.engine.sequence import Sequence
    from sparseengine.engine.speculative.gpu_rejection_sampling import VerifySamplingWorkspace, verify_gpu_batch
    from sparseengine.engine.speculative.tp_sync import SpeculativeTpSync
    from sparseengine.sampling_params import SamplingParams

    trials, vocab = 5000, 128
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    group = ParallelGroup(None, tuple(range(world)), rank, world)
    if world > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world, init_method=rendezvous,
                                device_id=device, timeout=timedelta(seconds=90))
    try:
        raw = torch.linspace(-3., 3., vocab)
        penalty, p = (0., 1.) if bounded else (.5, .9)
        seq = Sequence([5], SamplingParams(temperature=.7, top_k=40, top_p=p, presence_penalty=penalty,
                                           max_tokens=4, ignore_eos=True))
        seq.append_token(125)
        greedy = Sequence([5], SamplingParams(temperature=0, max_tokens=4, ignore_eos=True))
        seqs = [seq] * trials + [greedy] * 9
        batch = len(seqs)
        shard = raw.chunk(world)[rank].to(device).expand(batch, 2, -1).contiguous()
        work = VerifySamplingWorkspace(batch, vocab, device, seed=9151)
        from sparseengine.engine.speculative.protocol import DraftDistribution
        from sparseengine.engine.speculative.rng import DraftNoise

        draft_ids = torch.full((batch, 1), 125, dtype=torch.long, device=device)
        distribution = None
        if draft_kind != "point_mass":
            q_scores = (raw * .4 + (torch.arange(vocab) % 3 == 0)).float()
            support = torch.arange(0, vocab, 3) if draft_kind == "selector" else torch.arange(vocab)
            q = torch.softmax(q_scores[support] / .7, 0)
            draws = torch.multinomial(q, trials, replacement=True, generator=torch.Generator().manual_seed(2026))
            draft_ids[:trials, 0] = support[draws].to(device)
            if draft_kind == "selector":
                values = q.to(device).expand(batch, 1, -1).clone()
                values[trials:] = 0
                values[trials:, 0, -1] = 1
                draft_ids[trials:] = support[-1]
                distribution = DraftDistribution(values, support.to(device).expand_as(values))
            else:
                distribution = DraftDistribution(q_scores.chunk(world)[rank].to(device).expand(batch, 1, -1))
        if world > 1:
            draft_noise = DraftNoise(9151, device)
            for noise in (draft_noise, work.noise):
                draws = noise.uniforms(16, 19)
                peer_draws = draws.clone()
                dist.broadcast(peer_draws, src=0)
                torch.testing.assert_close(draws, peer_draws, rtol=0, atol=0)
        out = verify_gpu_batch(
            seqs, shard, torch.full((batch,), 125, dtype=torch.long, device=device),
            draft_ids, torch.ones(batch, dtype=torch.int32, device=device), distribution, default_eos_token_ids=(),
            generator=None, tp_sync=SpeculativeTpSync(group), workspace=work,
        )
        observed = torch.tensor([o.emitted_tokens[0] for o in out])
        assert (observed[trials:] == raw.argmax()).all()
        if bounded:
            # A large finite maximum still has probability one after temperature scaling.
            extreme = torch.zeros((1, 2, vocab), device=device)
            extreme[..., 85] = 3e38
            logits = extreme.chunk(world, dim=-1)[rank].contiguous()
            choice = torch.full((1, 1), 85, device=device, dtype=torch.long)
            q = DraftDistribution(logits[:, :1]) if draft_kind == "markov" else None
            outcome = verify_gpu_batch(
                [seq], logits, choice[:, 0], choice, torch.ones(1, device=device, dtype=torch.int32), q,
                default_eos_token_ids=(), generator=None, tp_sync=SpeculativeTpSync(group), workspace=work,
            )[0]
            assert outcome.emitted_tokens == [85, 85]
        if world > 1:
            # Compare every emitted token and retained count on every rank.
            payload = torch.tensor([[*o.emitted_tokens, *([-1] * (2-len(o.emitted_tokens))),
                                     o.retained_kv_slots] for o in out], device=device)
            peer = payload.clone()
            dist.broadcast(peer, src=0)
            torch.testing.assert_close(payload, peer)
        if world == 2 and not bounded and draft_kind == "point_mass":
            # A winning token on the remote vocabulary shard ends row 0.
            # Row 1 is forced after verification. Both ranks commit the same
            # clipped counts, and only rank zero owns the requested logprobs.
            eos = Sequence([5], SamplingParams(temperature=0, max_tokens=3, eos_token_ids=[100], logprobs=2))
            forced = Sequence([5], SamplingParams(temperature=0, max_tokens=3, ignore_eos=True,
                                                  benchmark_forced_token_ids=(7, 8, 9)))
            logits = torch.zeros((2, 3, vocab), device=device)
            for pos in range(3):
                logits[:, pos, 100 + pos] = 10
            def publish(packed, kept, tokens):
                assert kept.dtype == torch.int32 and kept.is_contiguous()
                assert tokens.tolist()[0][0] == 100
                assert tokens.tolist()[1][0] == 7
                event = torch.cuda.Event()
                host = packed.cpu()
                event.record()
                return host, event
            clipped = verify_gpu_batch(
                [eos, forced], logits.chunk(world, dim=-1)[rank].contiguous(),
                torch.tensor([5, 5], device=device), torch.tensor([[100, 101], [100, 101]], device=device),
                torch.full((2,), 2, dtype=torch.int32, device=device), None,
                default_eos_token_ids=(), generator=None, tp_sync=SpeculativeTpSync(group),
                workspace=work, on_publish=publish,
            ).outcomes()
            assert [row.emitted_tokens for row in clipped] == [[100], [7]]
            assert [row.retained_kv_slots for row in clipped] == [1, 1]
            assert bool(clipped[0].token_logprobs) == (rank == 0)
        scores = raw.double()
        scores[125] -= penalty
        ordered, ids = scores.topk(40)
        mass = torch.softmax(ordered / .7, dim=0)
        keep = (mass.cumsum(0) - mass) < p
        target = torch.zeros_like(scores)
        target[ids[keep]] = mass[keep] / mass[keep].sum()
        counts = observed[:trials].bincount(minlength=vocab)
        assert counts[target == 0].sum() == 0
        tv = float(.5 * (counts / trials - target).abs().sum())
        support = target > 0
        expected = trials * target[support]
        chi = ((counts[support] - expected).square() / expected).sum()
        dof = support.sum().double() - 1
        p_value = float(torch.special.gammaincc(dof / 2, chi / 2))
        if rank == 0:
            Path(result_file).write_text(json.dumps(dict(
                trials=trials, world=world, draft_kind=draft_kind, temperature=.7, top_k=40, top_p=p, presence_penalty=penalty,
                tv=tv, chi_square=float(chi), p_value=p_value,
                counts=counts.tolist(), target=target.tolist(),
            )))
        assert tv < .05 and p_value > .001, (tv, chi)
    finally:
        if world > 1:
            dist.destroy_process_group()


@pytest.mark.parametrize("draft_kind", ["point_mass", "selector", "markov"])
@pytest.mark.parametrize("world,bounded", [(1, False), (2, False), (2, True)])
def test_mixed_sampling_matches_exact_target_and_commits_identically(world, bounded, draft_kind, tmp_path, record_property):
    import json

    if torch.cuda.device_count() < world:
        pytest.skip(f"requires {world} CUDA devices")
    result = tmp_path / "result.json"
    args = (world, (tmp_path / "group").as_uri(), str(result), bounded, draft_kind)
    if world == 1:
        _check_sampled_chain_distribution(0, *args)
    else:
        torch.multiprocessing.spawn(_check_sampled_chain_distribution, args=args, nprocs=world)
    record_property("distribution", json.dumps(json.loads(result.read_text())))
