"""Native MTP proposal with target-aligned latent slots and split draft graphs."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from sparseengine.engine.sequence import Sequence
from sparseengine.engine.speculative.confidence_scheduler import ConfidenceScheduler
from sparseengine.engine.speculative.protocol import (
    SpeculativeProposal,
    VerificationOutcome,
)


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
        store,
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
        self.store = store
        attention = mtp_layer.self_attn.mla_attention
        provider = getattr(attention, "provider", None)
        self.paged_attention = getattr(provider, "run_draft_latent", None)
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

    @torch.inference_mode()
    def ingest(self, seq, start, tokens, hidden, slots):
        if not tokens:
            return
        prev = self.store.previous_hidden(seq.seq_id, start)
        skip = max(0, len(tokens) - self.store.window_size) if self.store.window_size else 0
        for lo in range(skip, len(tokens), 4096):
            hi = min(lo + 4096, len(tokens))
            pos = torch.arange(start + lo, start + hi, device=self.device)
            missing = lo == 0 and prev is None
            if lo:
                predecessors = hidden[lo - 1:hi - 1]
            else:
                first = torch.zeros_like(hidden[:1]) if missing else prev.unsqueeze(0)
                predecessors = torch.cat((first, hidden[:hi - 1]))
            ids = torch.tensor(tokens[lo:hi], device=self.device)
            latent = self.mtp_layer.project_kv_only(self.embed_tokens(ids), predecessors, pos, self.rotary_emb)
            self.store.write_span(seq.seq_id, start + lo, pos, [latent], None,
                                  slots[lo:hi] if slots is not None else None, missing_first=missing)
        self.store.set_previous_hidden(seq.seq_id, start + len(tokens), hidden[-1])

    def ingest_verify_hidden(self, seqs, hidden, width, retained_counts, tokens, committed_slots):
        for i, (seq, keep) in enumerate(zip(seqs, retained_counts)):
            slots = committed_slots[i] if committed_slots is not None else None
            self.ingest(seq, seq.decode_input_position, tokens[i], hidden[i * width:i * width + keep], slots)

    @torch.inference_mode()
    def propose(self, seqs, *, draft_budgets=None, max_allowed_width=None):
        k_max = self.num_speculative_tokens if max_allowed_width is None else max_allowed_width - 1
        entries = []
        for i, seq in enumerate(seqs):
            count = min(k_max, seq.max_tokens - seq.num_completion_tokens - 1)
            if draft_budgets is not None:
                count = min(count, draft_budgets[i])
            if count <= 0 or seq.is_recompute_decode:
                continue
            prev = self.store.previous_hidden(seq.seq_id, seq.decode_input_position)
            if prev is not None and self.store.has_context(seq.seq_id):
                entries.append((i, seq, prev, count))
        if not entries:
            return None
        batch = [item[1] for item in entries]
        real = len(batch)
        steps = max(item[3] for item in entries)
        ids = torch.tensor([seq.decode_input_token for seq in batch], device=self.device)
        pos = torch.tensor([seq.decode_input_position for seq in batch], device=self.device)
        prev = torch.stack([e[2] for e in entries])
        graph = None
        if self._use_step_graphs:
            graph = self._get_or_capture_step_graph(self._graph_batch_bucket(real), prev.shape[-1], prev.dtype)
        view = self.store.prepare_draft_attention_view(batch, steps)
        table = view.page_table
        cols = torch.arange(table.shape[1], device=self.device)
        scratch = view.write_slots.reshape(real, steps)
        ends = view.kv_seqlens - steps
        rows = torch.arange(real, dtype=torch.int32, device=self.device)
        cache = view.k_cache[0]
        attn = self.mtp_layer.self_attn
        use_conf = self.confidence_scheduler is not None and self.confidence_scheduler.enabled
        predictions, probabilities = [], []
        for step in range(steps):
            if graph is None:
                residual, q, new = self.mtp_layer.forward_pre_attn(self.embed_tokens(ids), prev, pos, self.rotary_emb)
            else:
                graph.tok_ids[:real].copy_(ids)
                graph.pos_ids[:real].copy_(pos)
                graph.prev_h[:real].copy_(prev)
                graph.pre_graph.replay()
                q, new = graph.q_abs[:real], graph.kv_latent[:real]
            cache.index_copy_(0, scratch[:, step], new)
            lengths = ends + step + 1
            if self.paged_attention is not None:
                out = self.paged_attention(q, cache, table, rows, lengths, attn.kv_lora_rank)
            else:
                active = cols < lengths[:, None]
                keys = cache[torch.where(active, table, table[:, :1]).long()]
                scores = torch.bmm(q, keys.transpose(1, 2)) * attn.mla_attention.spec.softmax_scale
                probs = scores.masked_fill(~active[:, None], float("-inf")).float().softmax(-1)
                out = torch.bmm(probs.to(keys.dtype), keys[..., :attn.kv_lora_rank])
            if graph is None:
                h = self.mtp_layer.forward_post_attn(out, residual)
                prev = self.mtp_layer.shared_head.norm(h)
                logits = self.lm_head(prev)
                vals, idx = logits.topk(min(8, logits.shape[-1]))
            else:
                graph.latent_out[:real].copy_(out)
                graph.post_graph.replay()
                vals, idx = graph.top_vals[:real], graph.top_idx[:real]
                prev = graph.normed_h[:real]
            ids = idx[:, 0].clone()
            predictions.append(ids)
            pos = pos + 1
            if use_conf:
                probabilities.append(vals.float().softmax(-1)[:, 0])
                if graph is None and all(
                    p < self.early_stop_survival_threshold for p in torch.stack(probabilities).prod(0).tolist()
                ):
                    break
        paths = torch.stack(predictions, dim=1).tolist()
        conf = torch.stack(probabilities, dim=1).tolist() if use_conf else None
        drafts, confidences = [[] for _ in seqs], [[] for _ in seqs]
        for i, (idx, _, _, count) in enumerate(entries):
            if conf is not None:
                survival = 1.
                for j, p in enumerate(conf[i][:count]):
                    survival *= p
                    if survival < self.early_stop_survival_threshold:
                        count = j + 1
                        break
                confidences[idx] = conf[i][:count]
            drafts[idx] = paths[i][:count]
        proposal = SpeculativeProposal(drafts, k_max)
        if use_conf:
            proposal, _ = self.confidence_scheduler.schedule(
                proposal, confidences, max_allowed_width=max_allowed_width,
            )
        return proposal if proposal.has_any_draft else None

    def on_verify_commit(
        self,
        seqs: list[Sequence],
        outcomes: list[VerificationOutcome],
    ) -> None:
        del seqs, outcomes

    def on_sequence_finished(self, seq_id: int) -> None:
        pass  # RuntimeState owns both the carry and physical KV.

    def clear(self):
        self._step_graphs.clear()


__all__ = ["MTPProposer"]
