import torch
import torch.nn as nn


class SingleHeadAttention(nn.Module):
    def __init__(self, embedding_dim: int, attention_dim: int):
        super().__init__()
        torch.manual_seed(0)
        self.key_gen = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.query_gen = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.value_gen = nn.Linear(embedding_dim, attention_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        keys = self.key_gen(x)
        queries = self.query_gen(x)
        values = self.value_gen(x)

        seq_len = keys.shape[1]
        d_k = keys.shape[2]

        scores = (queries @ keys.transpose(1, 2)) / (d_k ** 0.5)

        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        return torch.round(weights @ values, decimals=4)