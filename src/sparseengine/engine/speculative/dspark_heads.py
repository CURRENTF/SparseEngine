"""DSpark autoregressive bigram correction and learned acceptance probabilities."""
import torch
from torch import nn


class VanillaMarkovHead(nn.Module):
    def __init__(self, vocab_size, rank):
        super().__init__()
        if rank <= 0:
            raise ValueError("DSpark Markov rank must be positive.")
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.markov_w2 = nn.Linear(rank, vocab_size, bias=False)

    def forward(self, base_logits, anchors):
        prev = anchors
        tokens, predecessors = [], []
        for logits in base_logits.unbind(dim=1):
            embedding = self.markov_w1(prev)
            prev = (logits + self.markov_w2(embedding)).argmax(dim=-1)
            tokens.append(prev)
            predecessors.append(embedding)
        return torch.stack(tokens, dim=1), torch.stack(predecessors, dim=1)


class DSparkConfidenceHead(nn.Module):
    def __init__(self, hidden_size, markov_rank, with_markov):
        super().__init__()
        self.with_markov = with_markov
        self.proj = nn.Linear(hidden_size + (markov_rank if with_markov else 0), 1)

    def forward(self, hidden, predecessors):
        if self.with_markov:
            hidden = torch.cat((hidden, predecessors), dim=-1)
        return self.proj(hidden.to(self.proj.weight.dtype)).squeeze(-1).float().sigmoid()
