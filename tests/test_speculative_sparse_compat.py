"""Real target/draft parity across sparse storage and positional eviction boundaries."""
import gc
import json
import os
from types import SimpleNamespace

import pytest
import torch

from sparseengine.configs.speculative import normalize_speculative


@pytest.mark.parametrize("option,value", [
    *(("resolved_cache_sparse_method", method) for method in
      ("omnikv", "quest", "retroinfer", "kivi", "turboquant", "deltakv", "palu", "deepseek_v4")),
    ("kv_cache_layout", "head_slots"), ("resolved_prefix_cache_mode", "chain"),
])
def test_reject_incompatible_verify_before_cache_allocation(tmp_path, option, value):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["DFlashDraftModel"]}))
    config = SimpleNamespace(speculative_method="auto", speculative_draft_model=tmp_path)
    setattr(config, option, value)
    with pytest.raises(ValueError, match=value):
        normalize_speculative(config)


def _generate(target, draft, method):
    from sparseengine import LLM, SamplingParams

    config = dict(sparse_method=method, max_model_len=2048, max_num_batched_tokens=2048,
                  max_num_seqs_in_batch=2, max_num_seqs_in_gpu=2, max_decoding_seqs=2,
                  enable_prefix_caching=False, gpu_memory_utilization=.75,
                  sink_keep_tokens=4, recent_keep_tokens=32, decode_keep_tokens=32,
                  h2o_decode_budget=32, h2o_prefill_budget=64, h2o_prefill_score_window=16)
    if method == "rkv":
        config["rkv_decode_eviction"] = False
    if method == "pyramidkv":
        config["decode_eviction_interval"] = config["max_model_len"]
    if method == "skipkv":
        config.update(skipkv_compression_interval=config["max_model_len"],
                      skipkv_enable_sentence_scoring=False, skipkv_enable_activation_steering=False)
    if method == "kvzip":
        config.update(kv_cache_layout="token", kvzip_token_budget=32, kvzip_score_chunk_size=48)
    if draft:
        config.update(speculative_method="auto", speculative_draft_model=draft,
                      speculative_max_batch_size=2, speculative_draft_window_size=192)
    engine = LLM(target, **config)
    try:
        manager = engine.model_runner.cache_manager
        def free_slots():
            value = manager._num_free_slots
            return [int(n) for n in value] if isinstance(value, list) else [int(value)]
        free_before = free_slots()
        # Prompt compression and multiple decode window boundaries on distinct rows.
        prompts = [
            "The Moon orbits Earth. " * 24 + "Explain the phases of the Moon.",
            "The first prime number is two. " * 19 + "List the first ten prime numbers.",
        ]
        params = SamplingParams(temperature=0, max_tokens=80, ignore_eos=True, logprobs=2)
        if method == "kvzip":
            encoded = [engine.tokenizer.encode(prompt) for prompt in prompts]
            ids = [engine.add_request(tokens, params, context_length=len(tokens) - 10,
                                      context_prefix_length=2) for tokens in encoded]
        else:
            ids = [engine.add_request(prompt, params) for prompt in prompts]
        done = {}
        while not engine.is_finished():
            completed, _ = engine.step()
            done.update({sid: (tokens, tops) for sid, tokens, _, tops in completed})
        assert free_before == free_slots()
        tables = manager.seq_id_to_row
        assert not any(seq_id in table for table in (tables if isinstance(tables, list) else [tables])
                       for seq_id in ids)
        if draft:
            store = engine.model_runner.draft_kv_store
            assert not any(store.has_context(seq_id) for seq_id in ids)
            assert engine.speculative_stats()["verified_sequences"] > 0
        return [done[i] for i in ids], engine.speculative_stats(), free_before
    finally:
        engine.exit()


@pytest.mark.parametrize("method", ["snapkv", "streamingllm", "h2o", "rkv", "fp8_kv", "pyramidkv", "kvzip", "skipkv"])
def test_static_sparse_greedy_oracle(method, record_property):
    target = os.getenv("SPARSEENGINE_TEST_SPEC_TARGET")
    draft = os.getenv("SPARSEENGINE_TEST_SPEC_DRAFT")
    if method == "skipkv":
        target = os.getenv("SPARSEENGINE_TEST_SKIPKV_TARGET")
        draft = os.getenv("SPARSEENGINE_TEST_SKIPKV_DRAFT")
    if not torch.cuda.is_available() or not (target and draft):
        pytest.skip("requires CUDA and SPARSEENGINE_TEST_SPEC_TARGET / SPARSEENGINE_TEST_SPEC_DRAFT")
    base, _, base_slots = _generate(target, None, method)
    gc.collect()
    torch.cuda.empty_cache()
    spec, stats, spec_slots = _generate(target, draft, method)
    mismatches = []
    for row, ((left, base_top), (right, spec_top)) in enumerate(zip(base, spec, strict=True)):
        assert len(left) == len(right) == 80
        first = next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]), None)
        if first is not None:
            mismatches.append(dict(row=row, position=first, base_token=left[first], spec_token=right[first],
                                   baseline_top_logprobs=base_top[first], speculative_top_logprobs=spec_top[first]))
    record_property("parity", json.dumps(dict(method=method, base=base, spec=spec, stats=stats,
                                              base_free=base_slots, spec_free=spec_slots,
                                              first_divergences=mismatches)))
    assert not mismatches, mismatches
