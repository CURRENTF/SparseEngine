# Adapted from SGLang (python/sglang/srt/models/dspark.py, Apache-2.0).
"""DSpark autoregressive bigram correction and learned acceptance probabilities."""
import torch
from torch import nn
from torch.nn import functional as F

from sparseengine.engine.speculative.sharded_verify import sharded_argmax


class VanillaMarkovHead(nn.Module):
    def __init__(self, vocab_size, rank):
        super().__init__()
        if rank <= 0:
            raise ValueError("DSpark Markov rank must be positive.")
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.markov_w2 = nn.Linear(rank, vocab_size, bias=False)

        self.tp_group = None
        self.vocab_start = 0
        self.register_buffer("_w2_shard", None, persistent=False)

    def configure_tp_shard(self, vocab_start, vocab_end, tp_group):
        if not 0 <= vocab_start < vocab_end <= self.markov_w2.out_features:
            raise ValueError("DSpark Markov vocabulary must match the target LM head.")
        self._w2_shard = self.markov_w2.weight.detach()[vocab_start:vocab_end]
        self.tp_group = tp_group
        self.vocab_start = vocab_start

    def forward(self, base_logits, anchors, temperatures=None, noise=None):
        prev = anchors
        tokens, predecessors = [], []
        step_logits = []
        for step, logits in enumerate(base_logits.unbind(dim=1)):
            embedding = self.markov_w1(prev)
            if self.tp_group is None:
                prev = (logits + self.markov_w2(embedding)).argmax(dim=-1)
            else:
                local = logits + F.linear(embedding, self._w2_shard)
                prev = sharded_argmax(local, self.vocab_start, self.tp_group, temperatures, noise, step)
                if noise is not None:
                    step_logits.append(local)
            tokens.append(prev)
            predecessors.append(embedding)
        result = torch.stack(tokens, dim=1), torch.stack(predecessors, dim=1)
        return (*result, torch.stack(step_logits, dim=1)) if noise is not None else result


class DSparkConfidenceHead(nn.Module):
    def __init__(self, hidden_size, markov_rank, with_markov):
        super().__init__()
        self.with_markov = with_markov
        self.proj = nn.Linear(hidden_size + (markov_rank if with_markov else 0), 1)

    def forward(self, hidden, predecessors):
        if self.with_markov:
            hidden = torch.cat((hidden, predecessors), dim=-1)
        return self.proj(hidden.to(self.proj.weight.dtype)).squeeze(-1).float().sigmoid()
