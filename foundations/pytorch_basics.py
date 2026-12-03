import torch
import torch.nn
import torch.nn.functional as F
from torchtyping import TensorType


class Solution:
    def reshape(self, to_reshape: TensorType[float]) -> TensorType[float]:
        m, n = to_reshape.shape
        new_rows = (m * n) // 2
        reshaped = torch.reshape(to_reshape, (new_rows, 2))
        return torch.round(reshaped, decimals=4)

    def average(self, to_avg: TensorType[float]) -> TensorType[float]:
        mean_val = torch.mean(to_avg, dim=0)
        return torch.round(mean_val, decimals=4)

    def concatenate(
        self, cat_one: TensorType[float], cat_two: TensorType[float]
    ) -> TensorType[float]:
        concatenated = torch.cat((cat_one, cat_two), dim=1)
        return torch.round(concatenated, decimals=4)

    def get_loss(
        self, prediction: TensorType[float], target: TensorType[float]
    ) -> TensorType[float]:
        loss = F.mse_loss(prediction, target)
        return torch.round(loss, decimals=4)