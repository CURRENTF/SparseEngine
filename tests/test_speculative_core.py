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


if __name__ == "__main__":
    unittest.main()
