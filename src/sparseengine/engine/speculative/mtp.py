"""Native Multi-Token Prediction (MTP) speculative proposer with DSpark confidence scheduling.

Supports GLM-4.7-Flash (Glm4MoeLite) native layer-47 MTP with:
- Zero-copy in-place absorbed MLA latent KV buffers ([capacity, kv_lora_rank + rope_dim]).
- Multi-turn LRU prefix KV cache for agent workloads.
- Exact target-hidden refresh on accepted verify tokens so MTP KV never drifts.
- DSpark confidence-scheduled early stopping during autoregressive unrolling.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from sparseengine.engine.sequence import Sequence
from sparseengine.engine.speculative.confidence_scheduler import ConfidenceScheduler
from sparseengine.engine.speculative.protocol import (
    SpeculativeProposal,
    VerificationOutcome,
)


@dataclass
class _MTPSeqState:
    """Per-sequence contiguous absorbed-MLA latent buffer and trailing target hidden."""

    latent_buf: torch.Tensor | None  # [capacity, latent_dim]
    last_hidden: torch.Tensor | None  # [H]
    token_ids: list[int]  # tokens written into latent_buf[0:cached_len] (shifted by +1)
    cached_len: int
    capacity: int

    def ensure_capacity(
        self,
        needed: int,
        *,
        latent_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if self.latent_buf is not None and needed <= self.capacity:
            return
        new_cap = max(int(needed), max(self.capacity * 2, 1024))
        new_buf = torch.empty((new_cap, latent_dim), dtype=dtype, device=device)
        if self.latent_buf is not None and self.cached_len > 0:
            new_buf[: self.cached_len].copy_(self.latent_buf[: self.cached_len])
        self.latent_buf = new_buf
        self.capacity = new_cap


class _MTPPrefixCache:
    """Lightweight LRU cache of MTP latent KV prefixes for multi-turn agents."""

    def __init__(self, max_entries: int = 32, max_total_tokens: int = 131072) -> None:
        self._max_entries = int(max_entries)
        self._max_total_tokens = int(max_total_tokens)
        self._total_tokens = 0
        self._entries: OrderedDict[tuple[int, int, int], tuple[torch.Tensor, list[int]]] = OrderedDict()

    @staticmethod
    def _key(tokens: list[int] | tuple[int, ...]) -> tuple[int, int, int]:
        n = len(tokens)
        head = hash(tuple(tokens[: min(64, n)]))
        tail = hash(tuple(tokens[max(0, n - 64) : n]))
        return (n, head, tail)

    def lookup_prefix(
        self,
        prompt_tokens: tuple[int, ...] | list[int],
        hit_len: int,
        *,
        extra_room: int,
    ) -> _MTPSeqState | None:
        # MTP slot t stores pair (h_t, x_{t+1}), so hit_len target tokens correspond
        # to at most (hit_len - 1) committed MTP slots keyed by prompt_tokens[1:hit_len].
        need_slots = int(hit_len) - 1
        if need_slots <= 0 or len(prompt_tokens) < hit_len:
            return None
        query_shifted = list(prompt_tokens[1:hit_len])
        best: tuple[int, torch.Tensor, list[int]] | None = None
        for key, (buf, toks) in reversed(self._entries.items()):
            cand = min(need_slots, len(toks), int(buf.shape[0]))
            if cand <= 0:
                continue
            if best is not None and cand <= best[0]:
                continue
            if (
                toks[0] == query_shifted[0]
                and toks[cand - 1] == query_shifted[cand - 1]
                and toks[:cand] == query_shifted[:cand]
            ):
                best = (cand, buf, toks)
                if cand == need_slots:
                    self._entries.move_to_end(key)
                    break
        if best is None:
            return None
        matched, buf, toks = best
        cap = max(matched + int(extra_room), 1024)
        copy_buf = torch.empty((cap, buf.shape[1]), dtype=buf.dtype, device=buf.device)
        copy_buf[:matched].copy_(buf[:matched])
        return _MTPSeqState(
            latent_buf=copy_buf,
            last_hidden=None,
            token_ids=list(toks[:matched]),
            cached_len=matched,
            capacity=cap,
        )

    def insert(self, state: _MTPSeqState) -> None:
        if (
            state.latent_buf is None
            or state.cached_len < 64
            or state.cached_len > self._max_total_tokens
            or len(state.token_ids) < state.cached_len
        ):
            return
        toks = list(state.token_ids[: state.cached_len])
        key = self._key(toks)
        if key in self._entries:
            self._entries.move_to_end(key)
            return
        self._entries[key] = (state.latent_buf[: state.cached_len].clone(), toks)
        self._total_tokens += state.cached_len
        while self._entries and (
            len(self._entries) > self._max_entries
            or self._total_tokens > self._max_total_tokens
        ):
            _, (ev_buf, _) = self._entries.popitem(last=False)
            self._total_tokens -= int(ev_buf.shape[0])


@dataclass
class _MTPStepGraph:
    """Split CUDA Graph (pre-attention + post-attention/MoE/LM-head) for 1-layer MTP."""

    batch_capacity: int
    tok_ids: torch.Tensor
    pos_ids: torch.Tensor
    prev_h: torch.Tensor
    latent_out: torch.Tensor
    residual: torch.Tensor
    q_abs: torch.Tensor
    kv_latent: torch.Tensor
    normed_h: torch.Tensor
    top_vals: torch.Tensor
    top_idx: torch.Tensor
    pre_graph: torch.cuda.CUDAGraph
    post_graph: torch.cuda.CUDAGraph


class MTPProposer:
    """Native 1-layer MTP speculative proposer with DSpark confidence early-stopping."""

    name = "mtp"

    def __init__(
        self,
        *,
        model: nn.Module,
        num_speculative_tokens: int,
        confidence_scheduler: ConfidenceScheduler | None = None,
        device: torch.device,
        early_stop_survival_threshold: float = 0.08,
    ) -> None:
        mtp_layer = getattr(model, "mtp_layer", None)
        if mtp_layer is None:
            raise RuntimeError(
                "MTPProposer requires model.mtp_layer to be initialized and loaded."
            )
        self.model = model
        self.mtp_layer = mtp_layer
        self.embed_tokens = model.model.embed_tokens
        self.rotary_emb = model.model.rotary_emb
        self.lm_head = model.lm_head
        self.num_speculative_tokens = int(num_speculative_tokens)
        self.confidence_scheduler = confidence_scheduler
        self.device = device
        self.early_stop_survival_threshold = float(early_stop_survival_threshold)
        self.latent_dim = int(mtp_layer.latent_dim)
        self._seq_states: dict[int, _MTPSeqState] = {}
        self._prefix_cache = _MTPPrefixCache()
        self._step_graphs: dict[int, _MTPStepGraph] = {}
        self._use_step_graphs = (
            self.device.type == "cuda"
            and hasattr(self.mtp_layer, "forward_pre_attn")
            and hasattr(self.mtp_layer, "forward_post_attn")
        )

    @staticmethod
    def _graph_batch_bucket(real_bsz: int) -> int:
        for b in (1, 2, 4, 8, 16, 32):
            if real_bsz <= b:
                return b
        return real_bsz

    def _get_or_capture_step_graph(
        self,
        batch_cap: int,
        hidden_size: int,
        dtype: torch.dtype,
    ) -> _MTPStepGraph:
        g = self._step_graphs.get(batch_cap)
        if g is not None:
            return g
        attn = self.mtp_layer.self_attn
        local_heads = int(attn.local_heads)
        kv_rank = int(attn.kv_lora_rank)
        tok_ids = torch.zeros((batch_cap,), dtype=torch.long, device=self.device)
        pos_ids = torch.zeros((batch_cap,), dtype=torch.long, device=self.device)
        prev_h = torch.zeros((batch_cap, hidden_size), dtype=dtype, device=self.device)
        latent_out = torch.zeros(
            (batch_cap, local_heads, kv_rank), dtype=dtype, device=self.device
        )

        # Warmup eager once on capture stream before CUDA Graph capture.
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(stream):
            tok_emb = self.embed_tokens(tok_ids)
            res_w, _, _ = self.mtp_layer.forward_pre_attn(
                tok_emb, prev_h, pos_ids, self.rotary_emb
            )
            out_w = self.mtp_layer.forward_post_attn(latent_out, res_w)
            nh_w = self.mtp_layer.shared_head.norm(out_w)
            logits_w = self.lm_head(nh_w)
            top_k = min(8, int(logits_w.shape[-1]))
            torch.topk(logits_w, top_k, dim=-1)
        stream.synchronize()

        pre_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(pre_graph, stream=stream):
            tok_emb = self.embed_tokens(tok_ids)
            residual, q_abs, kv_latent = self.mtp_layer.forward_pre_attn(
                tok_emb, prev_h, pos_ids, self.rotary_emb
            )
        stream.synchronize()

        post_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(post_graph, stream=stream):
            out_h = self.mtp_layer.forward_post_attn(latent_out, residual)
            normed_h = self.mtp_layer.shared_head.norm(out_h)
            logits = self.lm_head(normed_h)
            top_vals, top_idx = torch.topk(logits, top_k, dim=-1)
        stream.synchronize()

        g = _MTPStepGraph(
            batch_capacity=batch_cap,
            tok_ids=tok_ids,
            pos_ids=pos_ids,
            prev_h=prev_h,
            latent_out=latent_out,
            residual=residual,
            q_abs=q_abs,
            kv_latent=kv_latent,
            normed_h=normed_h,
            top_vals=top_vals,
            top_idx=top_idx,
            pre_graph=pre_graph,
            post_graph=post_graph,
        )
        self._step_graphs[batch_cap] = g
        return g

    def _run_kv_only_ingest(
        self,
        tok_embeds: torch.Tensor,
        prev_h_tensor: torch.Tensor,
        pos_tensor: torch.Tensor,
        bufs: list[torch.Tensor],
        q_lens: list[int],
        w_starts: list[int],
    ) -> None:
        if hasattr(self.mtp_layer, "project_kv_only"):
            kv_latent = self.mtp_layer.project_kv_only(
                tok_embeds, prev_h_tensor, pos_tensor, self.rotary_emb
            )
            offset = 0
            for buf, q_len, w_start in zip(bufs, q_lens, w_starts):
                if q_len > 0:
                    buf[w_start : w_start + q_len].copy_(
                        kv_latent[offset : offset + q_len]
                    )
                    offset += q_len
        else:
            self.mtp_layer.forward_absorbed(
                token_embeds=tok_embeds,
                prev_hidden=prev_h_tensor,
                positions=pos_tensor,
                rotary_emb=self.rotary_emb,
                latent_bufs=bufs,
                seq_q_lens=q_lens,
                seq_write_starts=w_starts,
            )

    def _compute_mtp_logits(self, mtp_hidden: torch.Tensor) -> torch.Tensor:
        normed = self.mtp_layer.shared_head.norm(mtp_hidden)
        return self.lm_head(normed)

    @torch.inference_mode()
    def ingest_prefill_hidden(
        self,
        seqs: list[Sequence],
        target_hidden: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
    ) -> None:
        """Warm MTP latent KV cache from newly prefilled target final hidden states."""
        if not seqs or target_hidden is None or target_hidden.numel() == 0:
            return
        cu = cu_seqlens_q.tolist()
        dtype = target_hidden.dtype
        batch_toks: list[int] = []
        batch_pos: list[int] = []
        batch_h: list[torch.Tensor] = []
        bufs: list[torch.Tensor] = []
        q_lens: list[int] = []
        w_starts: list[int] = []
        updates: list[tuple[_MTPSeqState, int, list[int], torch.Tensor]] = []

        for idx, seq in enumerate(seqs):
            s_q = int(cu[idx])
            e_q = int(cu[idx + 1])
            chunk_len = e_q - s_q
            if chunk_len <= 0:
                continue
            seq_id = int(seq.seq_id)
            state = self._seq_states.get(seq_id)
            chunk_start_pos = int(seq.num_prefilled_tokens)
            if state is None:
                hit_len = int(getattr(seq, "prefix_cache_hit_len", 0))
                if hit_len > 1:
                    state = self._prefix_cache.lookup_prefix(
                        seq.prompt_token_ids,
                        hit_len,
                        extra_room=chunk_len + int(seq.max_tokens) + self.num_speculative_tokens + 4,
                    )
                if state is None:
                    state = _MTPSeqState(
                        latent_buf=None,
                        last_hidden=None,
                        token_ids=[],
                        cached_len=0,
                        capacity=0,
                    )
                self._seq_states[seq_id] = state

            # Pairs available inside this chunk: (h_t, x_{t+1}) for t in [chunk_start .. chunk_end - 2],
            # plus boundary pair (prev_chunk_last_hidden, x_{chunk_start}) if chunked prefill continued.
            seq_h = target_hidden[s_q:e_q]  # [chunk_len, H]
            seq_tok_ids = seq.token_ids
            pair_h_parts: list[torch.Tensor] = []
            pair_toks: list[int] = []
            pair_pos: list[int] = []
            if state.last_hidden is not None and chunk_start_pos > 0 and state.cached_len == chunk_start_pos - 1:
                pair_h_parts.append(state.last_hidden.unsqueeze(0))
                pair_toks.append(int(seq_tok_ids[chunk_start_pos]))
                pair_pos.append(chunk_start_pos)
            if chunk_len > 1:
                pair_h_parts.append(seq_h[:-1])
                for p in range(chunk_start_pos + 1, chunk_start_pos + chunk_len):
                    pair_toks.append(int(seq_tok_ids[p]))
                    pair_pos.append(p)

            n_pairs = len(pair_toks)
            last_h = seq_h[-1].detach().clone()
            if n_pairs > 0:
                state.ensure_capacity(
                    state.cached_len + n_pairs + self.num_speculative_tokens + 4,
                    latent_dim=self.latent_dim,
                    dtype=dtype,
                    device=self.device,
                )
                assert state.latent_buf is not None
                bufs.append(state.latent_buf)
                q_lens.append(n_pairs)
                w_starts.append(state.cached_len)
                batch_h.extend(pair_h_parts)
                batch_toks.extend(pair_toks)
                batch_pos.extend(pair_pos)
                updates.append((state, n_pairs, pair_toks, last_h))
            else:
                state.last_hidden = last_h

        if not bufs:
            return

        tok_tensor = torch.tensor(batch_toks, dtype=torch.long, device=self.device)
        pos_tensor = torch.tensor(batch_pos, dtype=torch.long, device=self.device)
        prev_h_tensor = batch_h[0] if len(batch_h) == 1 else torch.cat(batch_h, dim=0)
        tok_embeds = self.embed_tokens(tok_tensor)
        self._run_kv_only_ingest(
            tok_embeds, prev_h_tensor, pos_tensor, bufs, q_lens, w_starts
        )
        for state, n_pairs, pair_toks, last_h in updates:
            state.cached_len += n_pairs
            state.token_ids.extend(pair_toks)
            state.last_hidden = last_h

    @torch.inference_mode()
    def ingest_verify_hidden(
        self,
        seqs: list[Sequence],
        verify_hidden: torch.Tensor | None,
        verify_width: int,
        retained_counts: list[int],
        accepted_input_tokens: list[list[int]],
    ) -> None:
        """Commit accepted MTP slots and refresh slots >0 with true target hidden states."""
        if not seqs or verify_hidden is None:
            return
        w = int(verify_width)
        dtype = verify_hidden.dtype
        batch_toks: list[int] = []
        batch_pos: list[int] = []
        batch_h: list[torch.Tensor] = []
        bufs: list[torch.Tensor] = []
        q_lens: list[int] = []
        w_starts: list[int] = []
        refresh_updates: list[tuple[_MTPSeqState, int, list[int]]] = []

        for idx, (seq, keep, acc_tokens) in enumerate(
            zip(seqs, retained_counts, accepted_input_tokens)
        ):
            keep = int(keep)
            if keep <= 0:
                continue
            state = self._seq_states.get(int(seq.seq_id))
            if state is None:
                continue
            row_start = idx * w
            base_pos = int(seq.decode_input_position)
            # Slot (base_pos - 1) was already computed exactly during propose() step 0
            # from true (last_hidden, acc_tokens[0]) when state.cached_len == base_pos - 1.
            if state.cached_len == base_pos - 1 and state.latent_buf is not None:
                state.cached_len += 1
                state.token_ids.append(int(acc_tokens[0]))
                if keep > 1:
                    # Refresh slots [base_pos .. base_pos + keep - 2] with true target hidden states.
                    n_ref = keep - 1
                    state.ensure_capacity(
                        state.cached_len + n_ref + self.num_speculative_tokens + 4,
                        latent_dim=self.latent_dim,
                        dtype=dtype,
                        device=self.device,
                    )
                    assert state.latent_buf is not None
                    bufs.append(state.latent_buf)
                    q_lens.append(n_ref)
                    w_starts.append(state.cached_len)
                    batch_h.append(verify_hidden[row_start : row_start + n_ref])
                    ref_toks = [int(t) for t in acc_tokens[1:keep]]
                    batch_toks.extend(ref_toks)
                    batch_pos.extend(range(base_pos + 1, base_pos + keep))
                    refresh_updates.append((state, n_ref, ref_toks))
            state.last_hidden = verify_hidden[row_start + keep - 1].detach().clone()

        if bufs:
            tok_tensor = torch.tensor(batch_toks, dtype=torch.long, device=self.device)
            pos_tensor = torch.tensor(batch_pos, dtype=torch.long, device=self.device)
            prev_h_tensor = batch_h[0] if len(batch_h) == 1 else torch.cat(batch_h, dim=0)
            tok_embeds = self.embed_tokens(tok_tensor)
            self._run_kv_only_ingest(
                tok_embeds, prev_h_tensor, pos_tensor, bufs, q_lens, w_starts
            )
            for state, n_ref, ref_toks in refresh_updates:
                state.cached_len += n_ref
                state.token_ids.extend(ref_toks)

    @torch.inference_mode()
    def propose(self, seqs: list[Sequence]) -> SpeculativeProposal | None:
        """Autoregressively unroll 1-layer MTP with DSpark confidence early-stopping."""
        if not seqs:
            return None
        k_max = self.num_speculative_tokens
        drafts_batch: list[list[int]] = [[] for _ in seqs]
        confidences_batch: list[list[float]] = [[] for _ in seqs]

        eligible: list[tuple[int, _MTPSeqState, int, int, int]] = []
        for idx, seq in enumerate(seqs):
            remaining = int(seq.max_tokens) - int(seq.num_completion_tokens)
            state = self._seq_states.get(int(seq.seq_id))
            if (
                remaining <= 1
                or seq.is_recompute_decode
                or state is None
                or state.last_hidden is None
            ):
                continue
            cur_tok = int(seq.decode_input_token)
            cur_pos = int(seq.decode_input_position)
            if state.cached_len != cur_pos - 1:
                continue
            k_cap = min(k_max, remaining - 1)
            if k_cap <= 0:
                continue
            state.ensure_capacity(
                state.cached_len + k_cap + 2,
                latent_dim=self.latent_dim,
                dtype=state.last_hidden.dtype,
                device=self.device,
            )
            eligible.append((idx, state, cur_tok, cur_pos, k_cap))

        if not eligible:
            return None

        use_conf = (
            self.confidence_scheduler is not None and self.confidence_scheduler.enabled
        )
        max_steps = max(item[4] for item in eligible)

        if self._use_step_graphs:
            # Fully GPU-pipelined unroll: zero CPU<->GPU sync between steps!
            real_b = len(eligible)
            b_cap = self._graph_batch_bucket(real_b)
            h0 = eligible[0][1].last_hidden
            assert h0 is not None
            g = self._get_or_capture_step_graph(b_cap, int(h0.shape[-1]), h0.dtype)

            init_toks = [item[2] for item in eligible]
            init_pos = [item[3] for item in eligible]
            if b_cap > real_b:
                init_toks.extend([init_toks[0]] * (b_cap - real_b))
                init_pos.extend([init_pos[0]] * (b_cap - real_b))
            g.tok_ids.copy_(
                torch.tensor(init_toks, dtype=torch.long), non_blocking=True
            )
            g.pos_ids.copy_(
                torch.tensor(init_pos, dtype=torch.long), non_blocking=True
            )
            for local_i, item in enumerate(eligible):
                g.prev_h[local_i].copy_(item[1].last_hidden)

            attn = self.mtp_layer.self_attn
            scale = float(attn.mla_attention.spec.softmax_scale)
            kv_rank = int(attn.kv_lora_rank)
            bufs = [item[1].latent_buf for item in eligible]
            base_cached = [item[1].cached_len for item in eligible]

            pred_cols: list[torch.Tensor] = []
            prob_cols: list[torch.Tensor] = []
            for step in range(max_steps):
                if step > 0:
                    g.pos_ids.add_(1)
                g.pre_graph.replay()
                for local_i, (buf, c_len) in enumerate(zip(bufs, base_cached)):
                    w_start = c_len + step
                    w_end = w_start + 1
                    buf[w_start:w_end].copy_(g.kv_latent[local_i : local_i + 1])
                    k_full = buf[:w_end]
                    v_full = k_full[:, :kv_rank]
                    scores = torch.matmul(g.q_abs[local_i], k_full.transpose(0, 1)) * scale
                    probs = torch.softmax(scores.float(), dim=-1).to(v_full.dtype)
                    g.latent_out[local_i].copy_(torch.matmul(probs, v_full))
                g.post_graph.replay()
                pred_cols.append(g.top_idx[:real_b, 0].clone())
                if use_conf:
                    prob_cols.append(
                        torch.softmax(g.top_vals[:real_b].float(), dim=-1)[..., 0].clone()
                    )
                if step + 1 < max_steps:
                    # Feed next step directly on GPU — zero CPU sync!
                    g.tok_ids[:real_b].copy_(g.top_idx[:real_b, 0])
                    g.prev_h[:real_b].copy_(g.normed_h[:real_b])

            # Single GPU->CPU sync after all K unroll steps finish.
            preds_2d = torch.stack(pred_cols, dim=1).tolist()
            probs_2d = (
                torch.stack(prob_cols, dim=1).tolist() if use_conf else None
            )
            for local_i, (orig_idx, _, _, _, k_cap) in enumerate(eligible):
                row_preds = [int(t) for t in preds_2d[local_i][:k_cap]]
                if use_conf and probs_2d is not None:
                    row_probs = [float(c) for c in probs_2d[local_i][:k_cap]]
                    if self.early_stop_survival_threshold > 0.0:
                        surv = 1.0
                        keep_n = 0
                        for p_val in row_probs:
                            keep_n += 1
                            surv *= p_val
                            if surv < self.early_stop_survival_threshold:
                                break
                        row_preds = row_preds[:keep_n]
                        row_probs = row_probs[:keep_n]
                    confidences_batch[orig_idx] = row_probs
                drafts_batch[orig_idx] = row_preds
        else:
            # Portable / CPU unroll with immediate per-step early-stopping.
            active_indices = list(range(len(eligible)))
            cur_toks = [item[2] for item in eligible]
            cur_hiddens = [item[1].last_hidden for item in eligible]
            survivals = [1.0 for _ in eligible]

            for step in range(max_steps):
                step_active = [
                    a for a in active_indices if step < eligible[a][4]
                ]
                if not step_active:
                    break
                real_b = len(step_active)
                bufs = [eligible[a][1].latent_buf for a in step_active]
                w_starts = [eligible[a][1].cached_len + step for a in step_active]
                tok_t = torch.tensor(
                    [cur_toks[a] for a in step_active], dtype=torch.long, device=self.device
                )
                pos_t = torch.tensor(
                    [eligible[a][3] + step for a in step_active],
                    dtype=torch.long,
                    device=self.device,
                )
                prev_h_t = torch.stack([cur_hiddens[a] for a in step_active], dim=0)
                tok_emb = self.embed_tokens(tok_t)
                q_lens = [1] * real_b
                out_h = self.mtp_layer.forward_absorbed(
                    token_embeds=tok_emb,
                    prev_hidden=prev_h_t,
                    positions=pos_t,
                    rotary_emb=self.rotary_emb,
                    latent_bufs=bufs,
                    seq_q_lens=q_lens,
                    seq_write_starts=w_starts,
                )
                normed_h = self.mtp_layer.shared_head.norm(out_h)
                logits = self.lm_head(normed_h)
                if use_conf:
                    top_k = min(8, int(logits.shape[-1]))
                    top_vals, top_idx = torch.topk(logits, top_k, dim=-1)
                    top_probs = torch.softmax(top_vals.float(), dim=-1)[..., 0].tolist()
                    pred_ids = top_idx[..., 0].tolist()
                else:
                    pred_ids = torch.argmax(logits, dim=-1).tolist()
                    top_probs = [1.0] * real_b

                next_active: list[int] = []
                for local_i, a in enumerate(step_active):
                    orig_idx = eligible[a][0]
                    tok_id = int(pred_ids[local_i])
                    prob = float(top_probs[local_i])
                    drafts_batch[orig_idx].append(tok_id)
                    if use_conf:
                        confidences_batch[orig_idx].append(prob)
                    cur_toks[a] = tok_id
                    cur_hiddens[a] = normed_h[local_i].clone()
                    survivals[a] *= prob
                    if (
                        not use_conf
                        or self.early_stop_survival_threshold <= 0.0
                        or survivals[a] >= self.early_stop_survival_threshold
                    ):
                        next_active.append(a)
                active_indices = next_active

        if not any(drafts_batch):
            return None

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
        state = self._seq_states.pop(int(seq_id), None)
        if state is not None:
            self._prefix_cache.insert(state)

    def clear(self) -> None:
        self._seq_states.clear()
        self._prefix_cache._entries.clear()
        self._prefix_cache._total_tokens = 0
        self._step_graphs.clear()


__all__ = ["MTPProposer"]
