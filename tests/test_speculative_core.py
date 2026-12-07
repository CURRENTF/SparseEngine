"""Unit tests for lossless speculative verification, suffix proposing, and config validation."""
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
from sparseengine.engine.speculative.suffix_proposer import SuffixProposer
from sparseengine.sampling_params import SamplingParams


class SpeculativeRejectionSamplerTest(unittest.TestCase):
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

        # 1. Point-mass delta draft (Suffix / greedy draft): draft=1 every time.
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

        # 2. Mismatched explicit draft distribution q (MTP stochastic draft).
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


class SuffixProposerTest(unittest.TestCase):
    def test_longest_suffix_match_recent_tiebreak_and_bypass(self):
        """Verifies longest-match preference, recency tie-break, and None bypass."""
        proposer = SuffixProposer(num_speculative_tokens=4, min_n=2, max_n=6)

        # Prompt has two occurrences of (10, 20): older followed by [1, 2, 3, 4],
        # newer with longer context (9, 10, 20) followed by [77, 88, 99, 100].
        prompt = [10, 20, 1, 2, 3, 4, 9, 10, 20, 77, 88, 99, 100, 50, 9, 10, 20]
        seq = Sequence(prompt, SamplingParams(temperature=0.0, max_tokens=32))
        proposal = proposer.propose([seq])
        self.assertIsNotNone(proposal)
        self.assertEqual(proposal.draft_tokens[0], [77, 88, 99, 100])

        # Completely novel sequence with no repeating 2-grams -> dynamic bypass (None).
        novel = Sequence(list(range(1000, 1020)), SamplingParams(temperature=0.0, max_tokens=32))
        self.assertIsNone(proposer.propose([novel]))

    def test_shared_cross_turn_pool_matches_after_previous_request_finishes(self):
        """Verifies cross-turn completions feed future requests with >=3-gram matches."""
        proposer = SuffixProposer(num_speculative_tokens=3, min_n=2, max_n=6)
        seq1 = Sequence([1, 2, 3, 4], SamplingParams(temperature=0.0, max_tokens=32))
        # Simulate seq1 emitting a tool call pattern and finishing.
        from sparseengine.engine.speculative.protocol import VerificationOutcome

        proposer.on_verify_commit(
            [seq1],
            [
                VerificationOutcome(
                    emitted_tokens=[500, 501, 502, 503, 504, 505],
                    accepted_draft_tokens=0,
                    proposed_draft_tokens=0,
                    retained_kv_slots=6,
                )
            ],
        )
        proposer.on_sequence_finished(seq1.seq_id)

        # A new request whose tail matches [500, 501, 502] gets [503, 504, 505].
        seq2 = Sequence([900, 901, 500, 501, 502], SamplingParams(temperature=0.0, max_tokens=32))
        proposal = proposer.propose([seq2])
        self.assertIsNotNone(proposal)
        self.assertEqual(proposal.draft_tokens[0], [503, 504, 505])


class SpeculativeConfigValidationTest(unittest.TestCase):
    def _dummy_config(self, **overrides):
        base = dict(
            speculative_method=None,
            resolved_speculative_method="",
            num_speculative_tokens=None,
            resolved_num_speculative_tokens=0,
            speculative_ngram_min_n=2,
            speculative_ngram_max_n=8,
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

    def test_auto_resolves_mtp_for_glm4_and_suffix_for_qwen3(self):
        cfg_qwen = self._dummy_config(speculative_method="auto")
        normalize_speculative(cfg_qwen)
        self.assertEqual(cfg_qwen.resolved_speculative_method, "suffix")
        self.assertGreater(cfg_qwen.resolved_num_speculative_tokens, 0)

        cfg_glm = self._dummy_config(
            speculative_method="auto",
            hf_config=SimpleNamespace(model_type="glm4_moe_lite", num_nextn_predict_layers=1),
        )
        normalize_speculative(cfg_glm)
        self.assertEqual(cfg_glm.resolved_speculative_method, "mtp")
        self.assertGreater(cfg_glm.resolved_num_speculative_tokens, 0)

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
        with self.assertRaises(ValueError):
            normalize_speculative(self._dummy_config(speculative_method="mtp"))
        with self.assertRaises(ValueError):
            normalize_speculative(
                self._dummy_config(
                    speculative_method="suffix",
                    resolved_cache_sparse_method="quest",
                )
            )
        with self.assertRaises(ValueError):
            normalize_speculative(
                self._dummy_config(
                    speculative_method="suffix",
                    resolved_prefix_cache_mode="chain",
                )
            )
        with self.assertRaises(ValueError):
            normalize_speculative(
                self._dummy_config(
                    speculative_method="suffix",
                    num_speculative_tokens=0,
                )
            )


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

    def test_sparse_methods_accepted_and_incompatible_decode_eviction_rejected(self):
        from sparseengine.configs.speculative import normalize_speculative

        for sparse_method in ("snapkv", "streamingllm", "pyramidkv", "h2o", "kvzip", "rkv", "skipkv"):
            cfg = SimpleNamespace(
                speculative_method="suffix",
                speculative_draft_model=None,
                num_speculative_tokens=None,
                speculative_ngram_min_n=2,
                speculative_ngram_max_n=8,
                speculative_max_batch_size=16,
                speculative_confidence_scheduling=True,
                speculative_confidence_threshold=0.0,
                hf_config=SimpleNamespace(model_type="qwen3", num_nextn_predict_layers=0),
                resolved_cache_sparse_method=sparse_method,
                snapkv_decode_eviction=False,
                h2o_decode_eviction=False,
                kv_cache_layout="auto",
                attn_dp_size=1,
                resolved_prefix_cache_mode="disabled",
                enable_multimodal=False,
                runtime_layout=SimpleNamespace(linear_attention_layer_indices=()),
            )
            normalize_speculative(cfg)
            self.assertEqual(cfg.resolved_speculative_method, "suffix")

        # Decode-eviction SnapKV must still fail fast.
        bad_cfg = SimpleNamespace(
            speculative_method="suffix",
            speculative_draft_model=None,
            num_speculative_tokens=None,
            speculative_ngram_min_n=2,
            speculative_ngram_max_n=8,
            speculative_max_batch_size=16,
            speculative_confidence_scheduling=True,
            speculative_confidence_threshold=0.0,
            hf_config=SimpleNamespace(model_type="qwen3", num_nextn_predict_layers=0),
            resolved_cache_sparse_method="snapkv",
            snapkv_decode_eviction=True,
            h2o_decode_eviction=False,
            kv_cache_layout="auto",
            attn_dp_size=1,
            resolved_prefix_cache_mode="disabled",
            enable_multimodal=False,
            runtime_layout=SimpleNamespace(linear_attention_layer_indices=()),
        )
        with self.assertRaises(ValueError):
            normalize_speculative(bad_cfg)


class MTPProposerTest(unittest.TestCase):
    def test_dspark_early_stop_halts_unrolling_on_low_confidence(self):
        from sparseengine.engine.speculative.confidence_scheduler import ConfidenceScheduler
        from sparseengine.engine.speculative.mtp import MTPProposer
        from sparseengine.engine.cache_manager.draft_kv import DraftKVSpec, RingDraftKVStore

        class _TinySharedHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = torch.nn.Identity()

        class _TinyMTPLayer(torch.nn.Module):
            latent_dim = 8

            def __init__(self):
                super().__init__()
                self.shared_head = _TinySharedHead()
                self.calls = 0

                self.self_attn = SimpleNamespace(
                    kv_lora_rank=8, mla_attention=SimpleNamespace(spec=SimpleNamespace(softmax_scale=1.0))
                )

            def forward_pre_attn(self, embeds, prev, positions, rotary):
                self.calls += 1
                return prev, embeds.unsqueeze(1), embeds

            def forward_post_attn(self, output, residual):
                return output.squeeze(1) + residual

        class _TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mtp_layer = _TinyMTPLayer()
                self.model = SimpleNamespace(
                    embed_tokens=torch.nn.Embedding(32, 8),
                    rotary_emb=None,
                )
                # Zero weights -> uniform logits -> top-1 prob = 1/8 = 0.125 across top-8.
                self.lm_head = torch.nn.Linear(8, 32, bias=False)
                torch.nn.init.zeros_(self.lm_head.weight)

        model = _TinyModel()
        sched = ConfidenceScheduler(available_widths=(2, 4, 5), enabled=True)
        spec = DraftKVSpec(1, 1, 0, torch.float32, is_mla=True, mla_dim=8, carry_hidden_size=8)
        store = RingDraftKVStore(spec, 1, 16)
        store.bind_to_cache_manager(SimpleNamespace(device=torch.device("cpu")))
        proposer = MTPProposer(
            model=model,
            store=store,
            num_speculative_tokens=4,
            confidence_scheduler=sched,
            device=torch.device("cpu"),
            early_stop_survival_threshold=0.5,  # 0.125 < 0.5 -> stop after step 1!
        )
        seq = SimpleNamespace(
            seq_id=7,
            max_tokens=32,
            num_completion_tokens=1,
            is_recompute_decode=False,
            decode_input_token=5,
            decode_input_position=10,
        )
        store.write_span(7, 0, torch.arange(10), [torch.zeros(10, 8)], None, None, missing_first=True)
        store.set_previous_hidden(7, 10, torch.zeros(8))
        proposal = proposer.propose([seq])
        self.assertIsNotNone(proposal)
        # Must stop after 1 unroll call instead of wasting 4 unroll calls!
        self.assertEqual(model.mtp_layer.calls, 1)
        assert proposal is not None
        self.assertEqual(len(proposal.draft_tokens[0]), 1)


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

        proposal = proposer.propose([seq])
        assert proposal is not None
        assert len(proposal.draft_tokens[0]) == gamma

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
        assert proposal.draft_tokens[0] == expected_tokens[0].tolist()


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
