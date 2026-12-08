"""Unit tests for lossless speculative verification and config validation."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from sparseengine.configs.speculative import normalize_speculative
from sparseengine.engine.sequence import Sequence
from sparseengine.engine.speculative.protocol import SpeculativeProposal
from sparseengine.engine.speculative.rejection_sampler import (
    target_probabilities_1d,
    verify_speculative_batch,
)
from sparseengine.sampling_params import SamplingParams


class SpeculativeRejectionSamplerTest(unittest.TestCase):
    def test_eos_preserves_device_commit_count_dtype(self):
        from sparseengine.engine.speculative.gpu_rejection_sampling import _clip_eos

        seqs = [SimpleNamespace(ignore_eos=ignore, eos_token_ids=(5, 7)) for ignore in (False, True)]
        tokens = torch.tensor([[11, 7, 5], [5, 7, 11]], dtype=torch.long)
        counts = _clip_eos(seqs, tokens, torch.tensor([3, 3], dtype=torch.int32), ())
        torch.testing.assert_close(counts, torch.tensor([2, 3], dtype=torch.int32))

    def test_greedy_exactness_partial_full_and_zero_accept_with_eos_and_budget(self):
        """Catches greedy divergence, bonus-token drops, and KV-slot accounting bugs."""
        vocab = 32
        # Seq 0: accepts 2 of 3 drafts, rejects at pos=2 -> emits [d0, d1, target2] (3 tokens).
        seq0 = Sequence([1, 2, 3], SamplingParams(temperature=0.0, max_tokens=16))
        # Seq 1: accepts all 3 drafts -> emits [d0, d1, d2, bonus] (4 tokens).
        seq1 = Sequence([1, 2, 3], SamplingParams(temperature=0.0, max_tokens=16))
        # Seq 2: accepts draft 0 which IS EOS (token 9) -> must stop at 1 token, NOT emit bonus.
        seq2 = Sequence([1, 2, 3], SamplingParams(temperature=0.0, max_tokens=16, eos_token_ids=(9,)))
        # Seq 3: has remaining max_tokens=2 -> even if 3 drafts match, must emit exactly 2 tokens.
        seq3 = Sequence([1, 2, 3], SamplingParams(temperature=0.0, max_tokens=2))
        # Seq 4: proposed 0 drafts in a mixed verify batch -> emits 1 target token.
        seq4 = Sequence([1, 2, 3], SamplingParams(temperature=0.0, max_tokens=16))

        seqs = [seq0, seq1, seq2, seq3, seq4]
        width = 4  # K=3 -> W=4
        logits = torch.zeros((len(seqs), width, vocab), dtype=torch.float32)

        def set_peak(row: int, pos: int, tok: int) -> None:
            logits[row, pos, tok] = 10.0

        # Seq 0 targets: [5, 6, 11, 12], drafts: [5, 6, 7]
        for pos, tok in enumerate((5, 6, 11, 12)):
            set_peak(0, pos, tok)
        # Seq 1 targets: [4, 8, 15, 20], drafts: [4, 8, 15]
        for pos, tok in enumerate((4, 8, 15, 20)):
            set_peak(1, pos, tok)
        # Seq 2 targets: [9, 10, 11, 12], drafts: [9, 10, 11]
        for pos, tok in enumerate((9, 10, 11, 12)):
            set_peak(2, pos, tok)
        # Seq 3 targets: [13, 14, 15, 16], drafts: [13, 14, 15]
        for pos, tok in enumerate((13, 14, 15, 16)):
            set_peak(3, pos, tok)
        # Seq 4 targets: [25, 0, 0, 0], drafts: []
        set_peak(4, 0, 25)

        proposal = SpeculativeProposal(
            draft_tokens=[[5, 6, 7], [4, 8, 15], [9, 10, 11], [13, 14, 15], []],
            max_draft_tokens=3,
        )
        outcomes = verify_speculative_batch(seqs, logits, proposal)

        self.assertEqual(outcomes[0].emitted_tokens, [5, 6, 11])
        self.assertEqual(outcomes[0].accepted_draft_tokens, 2)
        self.assertEqual(outcomes[0].retained_kv_slots, 3)

        self.assertEqual(outcomes[1].emitted_tokens, [4, 8, 15, 20])
        self.assertEqual(outcomes[1].accepted_draft_tokens, 3)
        self.assertEqual(outcomes[1].retained_kv_slots, 4)

        self.assertEqual(outcomes[2].emitted_tokens, [9])
        self.assertEqual(outcomes[2].accepted_draft_tokens, 1)
        self.assertEqual(outcomes[2].retained_kv_slots, 1)

        self.assertEqual(outcomes[3].emitted_tokens, [13, 14])
        self.assertEqual(outcomes[3].accepted_draft_tokens, 1)
        self.assertEqual(outcomes[3].retained_kv_slots, 2)

        self.assertEqual(outcomes[4].emitted_tokens, [25])
        self.assertEqual(outcomes[4].accepted_draft_tokens, 0)
        self.assertEqual(outcomes[4].retained_kv_slots, 1)

    def test_greedy_penalties_match_incremental_autoregressive_penalties(self):
        """Catches stale penalty sets across accepted draft tokens within one verify step."""
        seq = Sequence(
            [1, 2],
            SamplingParams(temperature=0.0, max_tokens=10, presence_penalty=2.0),
        )
        # Pos 0: token 5 wins (score 6.0 vs token 6 score 5.0).
        # Pos 1: token 5 has raw score 6.0, token 6 has raw score 5.0. After token 5
        # was emitted at pos 0, presence_penalty=2.0 drops token 5 to 4.0, so token 6
        # MUST win at pos 1!
        logits = torch.zeros((1, 3, 16), dtype=torch.float32)
        logits[0, 0, 5] = 6.0
        logits[0, 0, 6] = 5.0
        logits[0, 1, 5] = 6.0
        logits[0, 1, 6] = 5.0
        proposal = SpeculativeProposal(draft_tokens=[[5, 5]], max_draft_tokens=2)
        outcomes = verify_speculative_batch([seq], logits, proposal)
        self.assertEqual(outcomes[0].emitted_tokens, [5, 6])
        self.assertEqual(outcomes[0].accepted_draft_tokens, 1)
        self.assertEqual(outcomes[0].retained_kv_slots, 2)

    def test_stochastic_delta_and_explicit_draft_match_exact_target_distribution(self):
        """Mathematical oracle: empirical first-token distribution must match p(x) exactly."""
        raw_logits = torch.tensor([2.1, 1.4, 0.7, -0.2, -1.0, 0.3], dtype=torch.float32)
        temperature = 0.8
        top_p = 0.9
        top_k = 5
        p_exact = target_probabilities_1d(
            raw_logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        logits = raw_logits.view(1, 1, -1).expand(1, 2, -1).contiguous()
        seq = Sequence(
            [0, 1],
            SamplingParams(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=16,
            ),
        )

        # 1. Point-mass delta draft (greedy draft): draft=1 every time.
        gen = torch.Generator(device="cpu").manual_seed(12345)
        n_trials = 12000
        counts_delta = torch.zeros(raw_logits.numel(), dtype=torch.float64)
        proposal_delta = SpeculativeProposal(draft_tokens=[[1]], max_draft_tokens=1)
        for _ in range(n_trials):
            out = verify_speculative_batch([seq], logits, proposal_delta, generator=gen)[0]
            counts_delta[out.emitted_tokens[0]] += 1
        emp_delta = (counts_delta / n_trials).float()
        tv_delta = 0.5 * float(torch.abs(emp_delta - p_exact).sum().item())
        self.assertLess(tv_delta, 0.02, f"Delta rejection TV distance too large: {tv_delta}")

        # 2. Mismatched explicit draft distribution q (stochastic draft).
        q = torch.tensor([0.10, 0.45, 0.25, 0.10, 0.05, 0.05], dtype=torch.float32)
        counts_q = torch.zeros(raw_logits.numel(), dtype=torch.float64)
        for _ in range(n_trials):
            draft_tok = int(torch.multinomial(q, 1, generator=gen).item())
            proposal_q = SpeculativeProposal(
                draft_tokens=[[draft_tok]],
                max_draft_tokens=1,
                draft_probs=[q.unsqueeze(0)],
            )
            out = verify_speculative_batch([seq], logits, proposal_q, generator=gen)[0]
            counts_q[out.emitted_tokens[0]] += 1
        emp_q = (counts_q / n_trials).float()
        tv_q = 0.5 * float(torch.abs(emp_q - p_exact).sum().item())
        self.assertLess(tv_q, 0.02, f"Explicit-q rejection TV distance too large: {tv_q}")


class SpeculativeConfigValidationTest(unittest.TestCase):
    def _dummy_config(self, **overrides):
        base = dict(
            speculative_method=None,
            resolved_speculative_method="",
            num_speculative_tokens=None,
            resolved_num_speculative_tokens=0,
            speculative_max_batch_size=16,
            hf_config=SimpleNamespace(model_type="qwen3", num_nextn_predict_layers=0),
            resolved_cache_sparse_method="",
            kv_cache_layout="auto",
            attn_dp_size=1,
            resolved_prefix_cache_mode="radix",
            enable_multimodal=False,
            runtime_layout=SimpleNamespace(linear_attention_layer_indices=()),
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_auto_requires_draft_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "speculative_draft_model"):
            normalize_speculative(self._dummy_config(speculative_method="auto"))


    def test_checkpoint_width_binding_and_explicit_family_validation(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from sparseengine.method_registry import DraftKVBindingMode

        with TemporaryDirectory() as root:
            path = Path(root) / "config.json"
            path.write_text(json.dumps({"architectures": ["DSparkDraftModel"], "block_size": 7}))
            cfg = self._dummy_config(speculative_method="auto", speculative_draft_model=root)
            normalize_speculative(cfg)
            self.assertEqual(cfg.resolved_num_speculative_tokens + 1, 8)
            self.assertIs(cfg.resolved_speculative_verify_contract.default_draft_kv_binding,
                          DraftKVBindingMode.SHARED_SLOTS)
            cfg.enable_prefix_cache_offload = True
            normalize_speculative(cfg)
            self.assertIs(cfg.resolved_speculative_verify_contract.default_draft_kv_binding,
                          DraftKVBindingMode.BOUNDED_RING)
            cfg.speculative_method = "dflash2"
            with self.assertRaisesRegex(ValueError, "incompatible"):
                normalize_speculative(cfg)

    def test_explicit_incompatible_modes_fail_fast(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path

        for method in ("mtp", "eagle", "suffix", "ngram"):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "Unsupported speculative_method"):
                normalize_speculative(self._dummy_config(speculative_method=method))
        with TemporaryDirectory() as root:
            (Path(root) / "config.json").write_text('{"architectures":["DFlashDraftModel"]}')
            for overrides, message in (
                ({"resolved_cache_sparse_method": "quest"}, "quest"),
                ({"resolved_cache_sparse_method": "omnikv"}, "omnikv"),
                ({"resolved_prefix_cache_mode": "chain"}, "chain"),
                ({"attn_dp_size": 2}, "attn_dp_size"),
                ({"num_speculative_tokens": 0}, "num_speculative_tokens"),
                ({"resolved_cache_sparse_method": "h2o", "h2o_decode_eviction": True}, "h2o_decode_eviction"),
                ({"resolved_cache_sparse_method": "rkv", "rkv_decode_eviction": True}, "rkv_decode_eviction"),
                ({"resolved_cache_sparse_method": "snapkv", "snapkv_decode_eviction": True}, "snapkv_decode_eviction"),
            ):
                with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                    normalize_speculative(self._dummy_config(
                        speculative_method="auto", speculative_draft_model=root, **overrides
                    ))


class ConfidenceSchedulerTest(unittest.TestCase):
    def test_survival_pruning_truncates_low_confidence_tail_and_selects_valid_bucket(self):
        from sparseengine.engine.speculative.confidence_scheduler import (
            ConfidenceScheduler,
            build_verify_width_buckets,
        )
        from sparseengine.engine.speculative.protocol import SpeculativeProposal

        buckets = build_verify_width_buckets(16)
        self.assertIn(16, buckets)
        self.assertEqual(buckets, tuple(sorted(set(buckets))))

        sched = ConfidenceScheduler(
            available_widths=buckets,
            enabled=True,
            min_survival_threshold=0.25,
        )
        # Seq 0: high confidence for 3 tokens (0.9^3=0.729 >= 0.25), then cliff (0.1 -> 0.0729 < 0.25)
        # Seq 1: very low confidence immediately (0.05 < 0.25)
        proposal = SpeculativeProposal(
            draft_tokens=[list(range(10, 25)), list(range(30, 45))],
            max_draft_tokens=15,
            draft_probs=None,
        )
        confs = [
            [0.9, 0.9, 0.9, 0.1] + [0.1] * 11,
            [0.05] * 15,
        ]
        scheduled, decision = sched.schedule(proposal, confs)
        self.assertEqual(len(scheduled.draft_tokens[0]), 3)
        self.assertEqual(len(scheduled.draft_tokens[1]), 0)
        self.assertIn(scheduled.verify_width, buckets)
        self.assertGreaterEqual(scheduled.verify_width, 4)
        self.assertLess(scheduled.verify_width, 16)
        self.assertEqual(decision.selected_width, scheduled.verify_width)

    def test_disabled_scheduler_is_identity(self):
        from sparseengine.engine.speculative.confidence_scheduler import ConfidenceScheduler
        from sparseengine.engine.speculative.protocol import SpeculativeProposal

        sched = ConfidenceScheduler(available_widths=(4, 8, 12, 16), enabled=False)
        proposal = SpeculativeProposal(
            draft_tokens=[[1, 2, 3, 4, 5]],
            max_draft_tokens=15,
            draft_probs=None,
        )
        scheduled, _ = sched.schedule(proposal, [[0.01, 0.01, 0.01, 0.01, 0.01]])
        self.assertEqual(scheduled.draft_tokens, [[1, 2, 3, 4, 5]])
        self.assertEqual(scheduled.verify_width, 16)


class DFlashDraftModelTest(unittest.TestCase):
    def _tiny_cfg(self) -> dict:
        return {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 512,
            "rope_theta": 1_000_000.0,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 99,
                "target_layer_ids": [1, 3],
            },
        }

    def _compare_blocks(self, model, states, embeddings, positions):
        from sparseengine.engine.cache_manager.draft_kv import RingDraftKVStore

        store = RingDraftKVStore(model.kv_spec(), len(states), 32)
        store.bind_to_cache_manager(SimpleNamespace(device=torch.device("cpu")))
        seqs = [SimpleNamespace(seq_id=i) for i in range(len(states))]
        singles = []
        for i, (keys, values) in enumerate(states):
            count = keys[0].shape[0]
            store.write_span(i, 0, torch.arange(count), keys, values, None)
            pad = (0, 0, 0, 0, 0, model.block_size)
            singles.append(model.draft_block(
                embeddings[i], positions[i], [torch.nn.functional.pad(k, pad) for k in keys],
                [torch.nn.functional.pad(v, pad) for v in values], count,
            ))
        view = store.prepare_draft_attention_view(seqs, model.block_size)
        batched = model.draft_block_batch(torch.cat(embeddings), torch.cat(positions), view)
        return singles, batched.view(len(states), model.block_size, -1)

    def test_draft_block_batch_matches_single_seq_draft_block(self):
        from sparseengine.engine.speculative.dflash import DFlashDraftModel

        torch.manual_seed(7)
        cfg = self._tiny_cfg()
        model = DFlashDraftModel(cfg, device=torch.device("cpu"), dtype=torch.float32)

        block_size = 8
        cached_lens = [7, 13]
        states = []
        noise_embs = []
        noise_poss = []
        for c_len in cached_lens:
            raw_feat = torch.randn(c_len, 2 * 64)
            pos_ctx = torch.arange(c_len, dtype=torch.long)
            k_list, v_list = model.project_context_features(raw_feat, pos_ctx)
            states.append((k_list, v_list))
            noise_embs.append(torch.randn(block_size, 64))
            noise_poss.append(torch.arange(c_len, c_len + block_size, dtype=torch.long))

        singles, batched = self._compare_blocks(model, states, noise_embs, noise_poss)
        for i in range(2):
            self.assertTrue(
                torch.allclose(batched[i], singles[i], atol=1e-5, rtol=1e-5),
                f"Batched DFlash mismatch for seq {i}: max_diff={(batched[i] - singles[i]).abs().max().item()}",
            )

    def test_rope_inv_freq_stays_fp32_under_bf16_model(self):
        from sparseengine.engine.speculative.dflash import DFlashDraftModel

        model = DFlashDraftModel(
            self._tiny_cfg(), device=torch.device("cpu"), dtype=torch.bfloat16
        )
        self.assertEqual(model.rotary_emb.inv_freq.dtype, torch.float32)

    def test_dflash2_conv_and_candidate_selector_batch_matches_single(self):
        from sparseengine.engine.speculative.dflash import DFlashDraftModel

        torch.manual_seed(11)
        cfg = self._tiny_cfg()
        cfg["vocab_size"] = 128
        cfg["dflash_config"].update(
            {
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 16,
                "selector_top_k": 8,
            }
        )
        model = DFlashDraftModel(cfg, device=torch.device("cpu"), dtype=torch.float32)
        self.assertTrue(model.is_dflash2)
        self.assertIsNotNone(model.candidate_selector)
        self.assertIsNotNone(model.layers[0].attention_conv)
        self.assertIsNotNone(model.layers[0].mlp_conv)
        # Non-zero base_kernel so two-tap causal conv actively mixes neighboring positions.
        with torch.no_grad():
            for layer in model.layers:
                layer.attention_conv.base_kernel.normal_(0.0, 0.2)
                layer.mlp_conv.base_kernel.normal_(0.0, 0.2)

        block_size = 8
        cached_lens = [5, 11]
        states, noise_embs, noise_poss = [], [], []
        for c_len in cached_lens:
            k_list, v_list = model.project_context_features(
                torch.randn(c_len, 2 * 64), torch.arange(c_len, dtype=torch.long)
            )
            states.append((k_list, v_list))
            noise_embs.append(torch.randn(block_size, 64))
            noise_poss.append(torch.arange(c_len, c_len + block_size, dtype=torch.long))

        singles, batched = self._compare_blocks(model, states, noise_embs, noise_poss)
        for i in range(2):
            self.assertTrue(
                torch.allclose(batched[i], singles[i], atol=1e-5, rtol=1e-5),
                f"DFlash2 batched mismatch for seq {i}",
            )

        # CandidateSelector produces valid top-k coherent paths and valid probabilities.
        logits = torch.randn(2, 7, 128)
        anchors = torch.tensor([3, 19], dtype=torch.long)
        path, confs = model.candidate_selector.select_greedy(
            batched[:, 1:8, :], logits, anchors, return_confidences=True
        )
        self.assertEqual(tuple(path.shape), (2, 7))
        self.assertEqual(tuple(confs.shape), (2, 7))
        self.assertTrue(bool(((confs > 0.0) & (confs <= 1.0)).all().item()))

if __name__ == "__main__":
    unittest.main()


def test_verify_begin_failure_releases_all_participants():
    import pytest
    from sparseengine.engine.runtime_state import RuntimeState

    calls = []
    def fail(*args, **kwargs):
        raise RuntimeError("recurrent staging failed")
    manager = SimpleNamespace(
        prepare_verify_graph_step=lambda *args, **kwargs: calls.append("allocate"),
        rollback_verify_step=lambda: calls.append("reclaim"),
    )
    recurrent = SimpleNamespace(begin_verify=fail, rollback_verify=lambda: calls.append("release"))
    state = RuntimeState(SimpleNamespace(), manager, recurrent)
    with pytest.raises(RuntimeError, match="staging failed"):
        state.begin_verify_step([SimpleNamespace(seq_id=4)], [[3]], verify_width=2, req_indices=torch.tensor([0]))
    state.rollback_verify_step()
    assert calls == ["allocate", "reclaim", "release"]


def test_dspark_logits_condition_on_predecessor_and_confidence_uses_same_embedding():
    from sparseengine.engine.speculative.dspark_heads import DSparkConfidenceHead, VanillaMarkovHead

    torch.manual_seed(31)
    markov = VanillaMarkovHead(11, 3)
    confidence = DSparkConfidenceHead(4, 3, True)
    base, hidden = torch.randn(3, 5, 11), torch.randn(3, 5, 4)
    anchors = torch.tensor([3, 8, 2])
    tokens, embeddings = markov(base, anchors)
    probs = confidence(hidden, embeddings)
    for i in range(3):
        prev = anchors[i]
        for j in range(5):
            emb = markov.markov_w1.weight[prev]
            prev = (base[i, j] + markov.markov_w2.weight @ emb).argmax()
            assert tokens[i, j] == prev
            features = torch.cat((hidden[i, j], emb))
            expected = torch.sigmoid(confidence.proj.weight[0] @ features + confidence.proj.bias[0])
            torch.testing.assert_close(probs[i, j], expected)
    assert ((0 < probs) & (probs < 1)).all()


def test_dspark_yarn_long_positions_match_frequency_endpoints():
    import math
    from sparseengine.engine.speculative.dflash import _DFlashRotaryEmbedding

    base, factor, dim, pos = 10_000_000, 32, 128, 10321
    rope = _DFlashRotaryEmbedding(dim, 262144, base, {
        "rope_type": "yarn", "factor": factor, "original_max_position_embeddings": 8192
    })
    cos, sin = rope(torch.tensor([pos]), torch.float32)
    angles = torch.tensor([pos, pos / (base ** ((dim - 2) / dim) * factor)])
    scale = 1 + 0.1 * math.log(factor)
    torch.testing.assert_close(cos[0, [0, dim // 2 - 1]], angles.cos() * scale)
    torch.testing.assert_close(sin[0, [0, dim // 2 - 1]], angles.sin() * scale)


def test_failed_draft_write_prevents_prefix_publication():
    import pytest
    from sparseengine.engine.runtime_state import RuntimeState

    calls = []
    slots = [torch.tensor([7])]
    cache = SimpleNamespace(
        commit_verify_step=lambda *args: slots,
        rollback_verify_step=lambda: calls.append("reclaim"),
        on_forward_end=lambda *args: calls.append("publish target prefix"),
    )
    prefix = SimpleNamespace(
        record_verify_tokens=lambda *args: calls.append("stage mixed prefix"),
        commit_pending_blocks=lambda *args: calls.append("publish mixed prefix"),
        finish_step=lambda: None,
    )
    state = RuntimeState(SimpleNamespace(), cache, prefix_cache_coordinator=prefix)
    state._verify_batch = ([2], 3)

    def fail(committed_slots):
        assert committed_slots is slots
        raise RuntimeError("draft write failed")

    with pytest.raises(RuntimeError, match="draft write failed"):
        state.commit_verify_step([SimpleNamespace(seq_id=2)], [1], [[13]], write_draft=fail)
    state.rollback_verify_step()
    assert calls == ["reclaim"]


def test_dspark_sample_from_anchor_aligns_query_block_and_hidden_slice():
    """Catches off-by-1 query block length and hidden slice shift for DSpark sample_from_anchor."""
    from sparseengine.engine.cache_manager.draft_kv import RingDraftKVStore
    from sparseengine.engine.speculative.dflash import DFlashDraftModel, DFlashProposer

    vocab_size = 32
    gamma = 4
    for sample_from_anchor in (True, False):
        torch.manual_seed(42)
        cfg = {
            "architectures": ["DSparkDraftModel"],
            "vocab_size": vocab_size,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 128,
            "dspark_config": {
                "block_size": gamma,
                "mask_token_id": 31,
                "target_layer_ids": [0],
                "markov_head_type": "vanilla",
                "markov_rank": 4,
                "enable_confidence_head": True,
                "sample_from_anchor": sample_from_anchor,
            },
        }
        model = DFlashDraftModel(cfg, device=torch.device("cpu"), dtype=torch.float32)
        expected_block = gamma if sample_from_anchor else gamma + 1
        assert model.sample_from_anchor is sample_from_anchor
        assert model.block_size == expected_block

        store = RingDraftKVStore(model.kv_spec(), 1, 16)
        store.bind_to_cache_manager(SimpleNamespace(device=torch.device("cpu")))
        embed = torch.nn.Embedding(vocab_size, 16)
        lm_head = torch.nn.Linear(16, vocab_size, bias=False)
        proposer = DFlashProposer(
            draft_model=model,
            store=store,
            embed_tokens=embed,
            lm_head=lm_head,
            num_speculative_tokens=gamma,
            device=torch.device("cpu"),
        )
        assert proposer.num_speculative_tokens == gamma

        seq = SimpleNamespace(
            seq_id=1,
            max_tokens=32,
            num_completion_tokens=1,
            is_recompute_decode=False,
            decode_input_token=7,
            decode_input_position=3,
        )
        k_ctx = [torch.randn(3, 2, 8)]
        v_ctx = [torch.randn(3, 2, 8)]
        store.write_span(1, 0, torch.arange(3), k_ctx, v_ctx, None)

        tokens, _ = proposer.run_draft_block(
            torch.tensor([7]), torch.tensor([3]),
            store.prepare_draft_attention_view([seq], expected_block), gamma,
        )

        # Independent oracle: run draft_block_batch directly and check start_col alignment.
        with torch.no_grad():
            ids = torch.full((1, expected_block), 31, dtype=torch.long)
            ids[0, 0] = 7
            pos = torch.arange(3, 3 + expected_block, dtype=torch.long)
            view = store.prepare_draft_attention_view([seq], expected_block)
            full_hidden = model.draft_block_batch(embed(ids.flatten()), pos, view).reshape(1, expected_block, 16)
            start_col = 0 if sample_from_anchor else 1
            expected_logits = torch.nn.functional.linear(
                full_hidden[:, start_col : start_col + gamma], lm_head.weight
            )
            expected_tokens, _ = model.markov_head(expected_logits, torch.tensor([7]))
        torch.testing.assert_close(tokens, expected_tokens)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class GpuSpeculativeProposalTest(unittest.TestCase):
    def test_gpu_packing_preserves_anchor_padding_and_short_drafts(self):
        from sparseengine.engine.speculative.protocol import GpuSpeculativeProposal
        from sparseengine.engine.speculative.verify_inputs import pack_verify_inputs

        device = torch.device("cuda:0")
        seqs = [
            SimpleNamespace(decode_input_token=anchor, decode_input_position=position)
            for anchor, position in ((7, 9), (8, 61), (9, 100))
        ]
        drafts = [[], [10, 11], [12]]
        width, graph_batch = 3, 4
        proposal = GpuSpeculativeProposal(
            draft_tokens_gpu=torch.tensor([[25, 26, 27], [10, 11, 13], [12, 14, 15]], device=device),
            draft_counts_gpu=torch.tensor([0, 2, 1], device=device, dtype=torch.int32),
            anchors_gpu=torch.tensor([7, 8, 9], device=device),
            positions_gpu=torch.tensor([9, 61, 100], device=device),
            verify_width=width,
        )
        ids = torch.empty(graph_batch * width, dtype=torch.long, device=device)
        pos = torch.empty_like(ids)
        host_ids = torch.empty_like(ids, device="cpu")
        host_pos = torch.empty_like(pos, device="cpu")
        pack_verify_inputs(seqs, drafts, width, host_ids, host_pos, host_ids, host_pos)
        pack_verify_inputs(seqs, proposal, width, ids, pos, None, None)
        torch.testing.assert_close(ids.cpu(), host_ids)
        torch.testing.assert_close(pos.cpu(), host_pos)

    def test_device_confidence_schedule_agrees_with_host_width_and_lengths(self):
        from sparseengine.engine.speculative.confidence_scheduler import ConfidenceScheduler

        scheduler = ConfidenceScheduler(available_widths=(4, 8), min_survival_threshold=.12)
        counts = [7, 3, 0, 6]
        conf = torch.tensor([
            [.9, .8, .55, .2, .1, .1, .1],
            [.8, .7, .6, .0, .0, .0, .0],
            [.0, .0, .0, .0, .0, .0, .0],
            [.9, .9, .9, .35, .35, .35, .0],
        ], dtype=torch.float32)
        host, _ = scheduler.schedule(SpeculativeProposal([list(range(n)) for n in counts], 7), conf.tolist())
        kept, width = scheduler.schedule_gpu(torch.tensor(counts, device="cuda", dtype=torch.int32), conf.cuda(), 7)
        assert width == host.verify_width
        assert kept.tolist() == [len(row) for row in host.draft_tokens]


def test_unpublished_verify_row_advances_replay_and_forced_row_publishes_recorded_token():
    from sparseengine.engine.scheduler import Scheduler

    replay = Sequence([1, 2, 3])
    replay.append_token(4)
    replay.append_token(5)
    replay.start_recompute_replay()
    replay.num_prefilled_tokens = replay.num_prompt_tokens
    forced = Sequence([1, 2], SamplingParams(
        max_tokens=3, ignore_eos=True, benchmark_forced_token_ids=(7, 8, 9), logprobs=1,
    ))
    forced.append_token(7)
    active = Sequence([1, 2], SamplingParams(temperature=0))
    seqs = [replay, forced, active]
    logits = torch.zeros(3, 3, 16)
    logits[:, 0, 2] = 12
    logits[2, 1, 3] = 12
    proposal = SpeculativeProposal([[], [], [2]], 2)
    outcomes = verify_speculative_batch(seqs, logits, proposal)

    assert outcomes[0].emitted_tokens == []
    assert outcomes[0].retained_kv_slots == 1
    assert outcomes[1].emitted_tokens == [8]
    torch.testing.assert_close(torch.tensor(outcomes[1].token_logprobs[0]), logits[1, 0].log_softmax(0)[8])
    assert outcomes[2].emitted_tokens == [2, 3]

    scheduler = object.__new__(Scheduler)
    scheduler.eos_token_ids = ()
    scheduler.decoding = seqs.copy()
    Scheduler.postprocess_multi_token(scheduler, seqs, outcomes, retain_finished=True)
    assert replay.completion_token_ids == [4, 5]
    assert not replay.is_recompute_replay
    assert forced.completion_token_ids == [7, 8]
    assert active.completion_token_ids == [2, 3]


def test_retiring_first_verify_preserves_optimistic_successor_slots():
    import numpy as np
    from sparseengine.engine.speculative.verify_runner import VerifyGraphBuffers
    from test_prefix_cache import _make_standard_manager_for_prefix

    manager = _make_standard_manager_for_prefix()
    manager.prefix_cache = None
    manager.enable_prefix_caching = False
    manager.row_logical_lens = np.zeros_like(manager.row_seq_lens)
    seq = Sequence([1, 2, 3])
    original = manager.num_free_slots
    prompt_slots = manager._allocate(seq.seq_id, 3)
    seq.append_token(4)
    row = manager.seq_id_to_row[seq.seq_id]
    width = 4
    def reserve():
        buf = VerifyGraphBuffers.allocate(batch_capacity=1, verify_width=width,
                                          device=torch.device("cpu"), pin_memory=False)
        args = {k: v for k, v in vars(buf).items() if k not in ("batch_capacity", "cu_seqlens_q")}
        manager.prepare_verify_graph_step([seq], [[5, 6, 7]], **args, publish_slots_outside_graph=True)
        return manager.detach_verify_allocation(), buf.slot_mapping.clone()

    first, first_slots = reserve()
    second, second_slots = reserve()
    assert not torch.isin(second_slots, first_slots).any()
    # The successor graph sees the first acceptance on device before either CPU commit.
    manager.buffer_req_to_token_slots[row, 5:9] = second_slots
    manager.resume_verify_allocation(first)
    manager.commit_verify_step([seq], [2], [[4, 5]], preserve_next_slots=True, next_inflight_width=width)
    assert manager.row_seq_lens[row] == 5 + width
    manager.resume_verify_allocation(manager.shift_detached_verify_allocation(second, np.array([2], dtype=np.int32)))
    manager.commit_verify_step([seq], [3], [[6, 7, 8]])
    assert manager.row_seq_lens[row] == 8
    torch.testing.assert_close(manager.buffer_req_to_token_slots[row, :8],
                               torch.cat((prompt_slots, first_slots[:2], second_slots[:3])))
    manager.free_seq(seq.seq_id)
    assert manager.num_free_slots == original


def test_speculative_scheduler_keeps_a_continuous_window_and_drains_boundaries():
    from collections import deque

    from sparseengine.engine.async_scheduling.scheduler import AsyncScheduler
    from sparseengine.engine.scheduler import Scheduler
    from sparseengine.engine.sequence import SequenceStatus
    from sparseengine.engine.speculative.protocol import VerificationOutcome

    requests = [
        Sequence([1, 2, 3], SamplingParams(max_tokens=256, eos_token_ids=[99])),
        Sequence([1, 2, 3], SamplingParams(max_tokens=256)),
    ]
    for seq in requests:
        seq.status = SequenceStatus.RUNNING
        seq.append_token(4)

    waiting = deque()
    decoding = deque(requests)
    launches = []
    completions = []
    released = []
    scheduled = []
    widths = (8, 4, 8, 2, 6)
    tickets = {}
    fail_next = False

    def call(method, ticket, seqs=None):
        nonlocal fail_next
        if method == "submit_speculative":
            if fail_next:
                fail_next = False
                raise ValueError("failed verify submission")
            index = len(launches)
            width = widths[index % len(widths)]
            launches.append((ticket, width))
            tickets[ticket] = (index, width, seqs)
            return width
        if method == "collect_speculative":
            index, width, batch = tickets.pop(ticket)
            completions.append(ticket)
            assert list(seqs) == ([requests[0].seq_id] if index == 8 else [])
            keep = index % width + 1
            return [
                VerificationOutcome([99] if index == 7 and seq is requests[0] else [5] * keep,
                                    keep - 1, width - 1, keep)
                for seq in batch
            ]
        assert method == "retire_async"
        released.extend(ticket)

    def schedule():
        row = ([waiting.popleft()], True, []) if waiting else (list(decoding), False, [])
        scheduled.append(row)
        return row

    scheduler = SimpleNamespace(
        waiting=waiting, decoding=decoding, schedule=schedule, eos_token_ids=(),
        prefill_execution_mode_counts=lambda: dict(chunked=0, full=0, raw_offload=0),
    )
    scheduler.postprocess_multi_token = lambda *args: Scheduler.postprocess_multi_token(scheduler, *args)
    runtime = SimpleNamespace(can_submit_speculative_async=lambda *args, **kwargs: True)
    runner = SimpleNamespace(
        runtime_state=runtime, call=call, speculative_controller=SimpleNamespace(max_batch_size=2),
        dflash_proposer=SimpleNamespace(num_speculative_tokens=7, store=SimpleNamespace(has_context=lambda _: True)),
    )
    sync = []
    engine = SimpleNamespace(
        model_runner=runner, scheduler=scheduler,
        config=SimpleNamespace(async_max_inflight=4, resolved_speculative_method="dspark"),
        _throughput_logger=SimpleNamespace(record_step=lambda *_: None, record_state=lambda *_: None),
        _step_sync=lambda *, scheduled: sync.append(scheduled),
    )
    overlap = AsyncScheduler(engine)
    overlap.step()
    assert len(launches) == 2 and len(completions) == 1
    assert overlap.pending[0].spec_width == 4

    import pytest
    fail_next = True
    with pytest.raises(ValueError, match="failed verify submission"):
        overlap.step()
    assert len(overlap.pending) == len(tickets) == 1
    assert all(seq.num_pending_outputs == 1 for seq in requests)

    for index in range(1, 24):
        before = len(launches), len(completions)
        overlap.step()
        if index == 8:
            assert len(launches) == before[0] and not overlap.pending
            assert released == [requests[0].seq_id]
        else:
            assert len(launches) == before[0] + (2 if index == 9 else 1)
            assert len(overlap.pending) == 1
        assert len(completions) == before[1] + 1

    waiting.append(Sequence([77]))
    previous = len(launches)
    overlap.step()  # a waiting prefill drains the in-flight successor
    assert not overlap.pending and len(launches) == previous
    overlap.step()
    assert sync[-1] is scheduled[-1] and sync[-1][1]
    overlap.step()
    previous = len(launches)
    overlap.step(drain=True)
    assert not overlap.pending and len(launches) == previous
    assert not tickets
    assert all(seq.num_pending_outputs == 0 for seq in requests)


def test_variable_width_reservations_match_sequential_slot_history(monkeypatch):
    import numpy as np
    from collections import deque
    from sparseengine.engine.cache_manager import standard
    from sparseengine.engine.cache_manager.methods import snapkv
    from sparseengine.engine.speculative.verify_runner import VerifyGraphBuffers
    from test_prefix_cache import _make_standard_manager_for_prefix

    class CpuProposal(list):
        def __init__(self, width, shortfall):
            super().__init__([[5] * (width - 1)])
            self.previous_shortfall = torch.tensor([shortfall], dtype=torch.int32)

    def pack_cpu_inputs(*_args):
        # Exercise the real cache preparation in CPU mode without the CUDA input kernel.
        pass

    for module in (standard, snapkv):
        monkeypatch.setattr(module, "GpuSpeculativeProposal", CpuProposal)
        monkeypatch.setattr(module, "pack_verify_inputs", pack_cpu_inputs)

    for sparse in (False, True):
        seq = Sequence([1, 2, 3], SamplingParams(max_tokens=256))
        seq.append_token(4)
        device = torch.device("cpu")
        if sparse:
            manager = object.__new__(snapkv.SnapKVCacheManager)
            manager.device = device
            manager.max_model_len = 256
            manager.num_layers = 2
            manager.kv_transformer_layer_indices = lambda: (0, 1)
            manager.buffer_req_to_token_slots = torch.zeros(2, 1, 256, dtype=torch.int32)
            manager.seq_id_to_row = [{seq.seq_id: 0} for _ in range(2)]
            manager.row_seq_lens = [np.asarray([3], dtype=np.int32) for _ in range(2)]
            manager.layer_batch_states = [SimpleNamespace(), SimpleNamespace()]
            manager._verify_static_buffers = {}
            manager._verify_layer_ids = None
            manager.free_rows = [deque(), deque()]
            manager.free_slots_stack = torch.stack([torch.arange(1, 257, dtype=torch.int32)] * 2)
            manager._num_free_slots = [253, 253]
            manager.buffer_req_to_token_slots[:, 0, :3] = torch.tensor([254, 255, 256])
            manager.reset_prefill_execution_state = lambda _: None
            manager._clear_prefill_attention_scores = lambda _: None
            manager._clear_decode_query_rows = lambda *_: None
            manager._raw_kv_prefetcher = SimpleNamespace(clear=lambda: None)
            manager.raw_kv_offload_buffer = SimpleNamespace(release_layer=lambda **_: None)
            manager._pyramidkv_long_prefill_offload_kind = lambda: None
            tables = list(manager.buffer_req_to_token_slots[:, 0])
            lengths = manager.row_seq_lens
        else:
            manager = _make_standard_manager_for_prefix()
            manager.prefix_cache = None
            manager.enable_prefix_caching = False
            manager.buffer_req_to_token_slots = torch.zeros(2, 256, dtype=torch.int32)
            manager.row_logical_lens = np.zeros_like(manager.row_seq_lens)
            manager.free_slots_stack = torch.arange(1, 257, dtype=torch.int32)
            manager._num_free_slots = 256
            manager._allocate(seq.seq_id, 3)
            row = manager.seq_id_to_row[seq.seq_id]
            tables = [manager.buffer_req_to_token_slots[row]]
            lengths = [manager.row_seq_lens[row:row + 1], manager.row_logical_lens[row:row + 1]]
        assert manager.num_free_slots == 253
        committed = [table[:3].tolist() for table in tables]
        widths = ([8, 4, 8, 2, 6, 3] * 4)
        counts = [1 + (height + i) % height for i, height in enumerate(widths)]
        pending = None

        def reserve(width, correction, expected_start):
            buf = VerifyGraphBuffers.allocate(batch_capacity=1, verify_width=width, device=device, pin_memory=False)
            args = {key: value for key, value in vars(buf).items()
                    if key not in ("batch_capacity", "cu_seqlens_q")}
            manager.prepare_verify_graph_step([seq], CpuProposal(width, correction), **args,
                                              publish_slots_outside_graph=False)
            assert buf.context_lens.item() == expected_start + width
            if sparse:
                slots, context, *_ = manager._get_verify_static_buffers(1, width)
                assert context.flatten().tolist() == [expected_start + width] * len(tables)
            else:
                slots = buf.slot_mapping.unsqueeze(0)
            for table, ids in zip(tables, slots, strict=True):
                table[expected_start:expected_start + width] = ids
            return manager.detach_verify_allocation(), slots.clone()

        for index, (width, keep) in enumerate(zip(widths, counts, strict=True)):
            old = len(committed[0])
            if pending is None:
                pending = reserve(width, 0, old)
            allocation, slots = pending
            if index == 5:
                # A failed successor after reservation must leave its predecessor intact.
                failed, _ = reserve(widths[index + 1], width - keep, old + keep)
                manager.resume_verify_allocation(failed)
                manager.rollback_verify_step()
                assert all(length.item() == old + width for length in lengths)
                # The successor may have written into the predecessor's rejected tail.
                assert all(table[old:old + keep].tolist() == ids[:keep].tolist()
                           for table, ids in zip(tables, slots, strict=True))

            next_width = widths[index + 1] if index + 1 < len(widths) else 0
            if next_width:
                successor, successor_slots = reserve(next_width, width - keep, old + keep)
                assert all(not torch.isin(new, prior).any()
                           for new, prior in zip(successor_slots, slots, strict=True))
            manager.resume_verify_allocation(allocation)
            assert seq.decode_input_position == old
            manager.commit_verify_step([seq], [keep], [[4] * keep], preserve_next_slots=bool(next_width),
                                       next_inflight_width=next_width)
            for _ in range(keep):
                seq.append_token(4)
            for layer, (expected, table, selected) in enumerate(zip(committed, tables, slots, strict=True)):
                expected.extend(selected[:keep].tolist())
                tail = successor_slots[layer].tolist() if next_width else []
                covered = len(expected) + next_width
                assert table[:covered].tolist() == expected + tail
                assert torch.count_nonzero(table[covered:]) == 0
            assert all(length.item() == len(committed[0]) + next_width for length in lengths)
            assert manager.num_free_slots == 256 - len(committed[0]) - next_width
            if next_width:
                pending = (manager.shift_detached_verify_allocation(
                    successor, np.asarray([width - keep], dtype=np.int32),
                ), successor_slots)
        assert seq.decode_input_position == len(committed[0])
        manager.free_seq(seq.seq_id)
        assert manager.num_free_slots == 256
