from typing import List
import torch
import torch.nn as nn


class Solution:

  def detect_dead_neurons(
      self, model: nn.Module, x: torch.Tensor
  ) -> List[float]:
    dead_fractions: List[float] = []
    with torch.no_grad():
      for module in model.children():
        x = module(x)
        if isinstance(module, nn.ReLU):
          if x.dim() >= 2:
            is_dead = (x == 0).all(dim=0)
          else:
            is_dead = x == 0
          frac = round(is_dead.float().mean().item(), 4)
          dead_fractions.append(frac)
    return dead_fractions

  def suggest_fix(self, dead_fractions: List[float]) -> str:
    if not dead_fractions:
      return "healthy"

    if any(f > 0.5 for f in dead_fractions):
      return "use_leaky_relu"

    if dead_fractions[0] > 0.3:
      return "reinitialize"

    strictly_increasing = all(
        dead_fractions[i] > dead_fractions[i - 1]
        for i in range(1, len(dead_fractions))
    )
    if strictly_increasing and dead_fractions[-1] > 0.1:
      return "reduce_learning_rate"

    if max(dead_fractions) < 0.1:
      return "healthy"

    return "healthy"