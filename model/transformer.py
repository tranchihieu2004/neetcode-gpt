import torch
import torch.nn as nn
from torchtyping import TensorType


class TransformerBlock(nn.Module):

    def __init__(self, model_dim: int, num_heads: int):
        super().__init__()
        torch.manual_seed(0)
        self.attention = self.MultiHeadedSelfAttention(model_dim, num_heads)
        self.linear_network = self.VanillaNeuralNetwork(model_dim)
        self.first_norm = nn.LayerNorm(model_dim)
        self.second_norm = nn.LayerNorm(model_dim)

    def forward(self, embedded: TensorType[float]) -> TensorType[float]:
        torch.manual_seed(0)
        # Nhánh 1: Pre-LN + Causal Multi-Head Self-Attention + Residual connection
        embedded = embedded + self.attention(self.first_norm(embedded))
        # Nhánh 2: Pre-LN + Feed-Forward Network + Residual connection
        embedded = embedded + self.linear_network(self.second_norm(embedded))
        return torch.round(embedded, decimals=4)

    class MultiHeadedSelfAttention(nn.Module):

        class SingleHeadAttention(nn.Module):

            def __init__(self, model_dim: int, head_size: int):
                super().__init__()
                torch.manual_seed(0)
                # Chiếu đầu vào sang Q, K, V với bias=False
                self.key_gen = nn.Linear(model_dim, head_size, bias=False)
                self.query_gen = nn.Linear(model_dim, head_size, bias=False)
                self.value_gen = nn.Linear(model_dim, head_size, bias=False)

            def forward(self, embedded: TensorType[float]) -> TensorType[float]:
                k = self.key_gen(embedded)
                q = self.query_gen(embedded)
                v = self.value_gen(embedded)

                # Tính attention scores và scale theo căn bậc hai của head_size
                scores = q @ torch.transpose(k, 1, 2)
                context_length, attention_dim = k.shape[1], k.shape[2]
                scores = scores / (attention_dim ** 0.5)

                # Che token tương lai (tam giác trên) bằng -inf trước khi softmax
                lower_triangular = torch.tril(torch.ones(context_length, context_length))
                mask = lower_triangular == 0
                scores = scores.masked_fill(mask, float("-inf"))

                scores = nn.functional.softmax(scores, dim=2)
                return scores @ v

        def __init__(self, model_dim: int, num_heads: int):
            super().__init__()
            torch.manual_seed(0)
            self.att_heads = nn.ModuleList([
                self.SingleHeadAttention(model_dim, model_dim // num_heads)
                for _ in range(num_heads)
            ])
            self.output_proj = nn.Linear(model_dim, model_dim, bias=False)

        def forward(self, embedded: TensorType[float]) -> TensorType[float]:
            # Chạy song song từng head, ghép theo chiều đặc trưng rồi chiếu đầu ra
            head_outputs = [head(embedded) for head in self.att_heads]
            concatenated = torch.cat(head_outputs, dim=2)
            return self.output_proj(concatenated)

    class VanillaNeuralNetwork(nn.Module):

        def __init__(self, model_dim: int):
            super().__init__()
            torch.manual_seed(0)
            # Mở rộng 4x -> ReLU -> thu về model_dim -> Dropout(0.2)
            self.up_projection = nn.Linear(model_dim, model_dim * 4)
            self.relu = nn.ReLU()
            self.down_projection = nn.Linear(model_dim * 4, model_dim)
            self.dropout = nn.Dropout(0.2)

        def forward(self, x: TensorType[float]) -> TensorType[float]:
            torch.manual_seed(0)
            return self.dropout(self.down_projection(self.relu(self.up_projection(x))))