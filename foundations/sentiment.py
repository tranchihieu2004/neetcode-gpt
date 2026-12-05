import torch
import torch.nn as nn
from torchtyping import TensorType


class Solution(nn.Module):

    def __init__(self, vocabulary_size: int):
        super().__init__()
        torch.manual_seed(0)
        self.embedding = nn.Embedding(vocabulary_size, 16)
        self.linear = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: TensorType[int]) -> TensorType[float]:
        # x shape: (B, T) -> embedded shape: (B, T, 16)
        embedded = self.embedding(x)
        # Average across the token/time dimension T -> shape: (B, 16)
        pooled = embedded.mean(dim=1)
        # Project to a single logit per sample -> shape: (B, 1)
        logits = self.linear(pooled)
        # Squash to (0, 1) and round to 4 decimal places -> shape: (B, 1)
        probs = self.sigmoid(logits)
        return torch.round(probs * 10000) / 10000