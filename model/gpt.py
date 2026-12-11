import torch
import torch.nn as nn
from torchtyping import TensorType

# 1. Nhớ thêm một lớp LayerNorm bổ sung sau chuỗi các Transformer block và trước lớp tuyến tính (Linear) cuối cùng
# 2. Khởi tạo các thành phần theo đúng thứ tự: Word embeddings, position embeddings, transformer blocks, final layer norm, và vocabulary projection.
class GPT(nn.Module):

    def __init__(self, vocab_size: int, context_length: int, model_dim: int, num_blocks: int, num_heads: int):
        super().__init__()
        torch.manual_seed(0)
        
        # 1. Lớp nhúng từ vựng: biến đổi ID của từng từ thành vector có kích thước model_dim
        self.word_embeddings = nn.Embedding(vocab_size, model_dim)
        
        # 2. Lớp nhúng vị trí: mã hóa thứ tự xuất hiện của từ (từ 0 đến context_length - 1) thành vector kích thước model_dim
        self.position_embeddings = nn.Embedding(context_length, model_dim)
        
        # 3. Chuỗi các khối TransformerBlock xếp chồng nối tiếp nhau
        self.transformer_blocks = nn.Sequential(
            *[self.TransformerBlock(model_dim, num_heads) for _ in range(num_blocks)]
        )
        
        # 4. Lớp chuẩn hóa LayerNorm cuối cùng trước khi chiếu ra kết quả
        self.final_norm = nn.LayerNorm(model_dim)
        
        # 5. Lớp chiếu tuyến tính: chuyển đổi vector đặc trưng (model_dim) thành điểm số cho từng từ trong từ điển (vocab_size)
        self.vocab_projection = nn.Linear(model_dim, vocab_size)

    def forward(self, context: TensorType[int]) -> TensorType[float]:
        torch.manual_seed(0)
        
        # 1. Cộng vector nhúng từ vựng + vector nhúng vị trí (dùng torch.arange để tạo chỉ số vị trí)
        token_emb = self.word_embeddings(context)
        positions = torch.arange(context.shape[1], device=context.device)
        pos_emb = self.position_embeddings(positions)
        x = token_emb + pos_emb

        # 2. Cho dữ liệu đi tuần tự qua các lớp Transformer block
        x = self.transformer_blocks(x)

        # 3. Áp dụng lớp LayerNorm cuối cùng, sau đó chiếu ra kích thước của bộ từ vựng (vocab_size)
        x = self.final_norm(x)
        logits = self.vocab_projection(x)

        # 4. Trả về điểm số thô (logits) đã làm tròn đến 4 chữ số thập phân (không dùng hàm softmax)
        return torch.round(logits, decimals=4)

    # Không chỉnh sửa phần code bên dưới dòng này
    class TransformerBlock(nn.Module):

        class MultiHeadedSelfAttention(nn.Module):

            class SingleHeadAttention(nn.Module):
                def __init__(self, model_dim: int, head_size: int):
                    super().__init__()
                    torch.manual_seed(0)
                    # Tạo các ma trận trọng số để sinh ra Key, Query, Value
                    self.key_gen = nn.Linear(model_dim, head_size, bias=False)
                    self.query_gen = nn.Linear(model_dim, head_size, bias=False)
                    self.value_gen = nn.Linear(model_dim, head_size, bias=False)
                
                def forward(self, embedded: TensorType[float]) -> TensorType[float]:
                    k = self.key_gen(embedded)
                    q = self.query_gen(embedded)
                    v = self.value_gen(embedded)

                    # Tính điểm tương đồng (attention scores) và chia cho căn bậc hai của chiều vector
                    scores = q @ torch.transpose(k, 1, 2) # @ tương đương với torch.matmul()
                    context_length, attention_dim = k.shape[1], k.shape[2]
                    scores = scores / (attention_dim ** 0.5)

                    # Tạo mặt nạ tam giác dưới (causal mask) để ngăn từ hiện tại nhìn thấy các từ ở tương lai
                    lower_triangular = torch.tril(torch.ones(context_length, context_length))
                    mask = lower_triangular == 0
                    scores = scores.masked_fill(mask, float('-inf'))
                    scores = nn.functional.softmax(scores, dim = 2)

                    return scores @ v
                
            def __init__(self, model_dim: int, num_heads: int):
                super().__init__()
                torch.manual_seed(0)
                # Khởi tạo danh sách nhiều đầu attention chạy song song
                self.att_heads = nn.ModuleList()
                for i in range(num_heads):
                    self.att_heads.append(self.SingleHeadAttention(model_dim, model_dim // num_heads))
                self.output_proj = nn.Linear(model_dim, model_dim, bias=False)

            def forward(self, embedded: TensorType[float]) -> TensorType[float]:
                # Gom kết quả từ tất cả các head lại và chiếu qua lớp tuyến tính đầu ra
                head_outputs = []
                for head in self.att_heads:
                    head_outputs.append(head(embedded))
                concatenated = torch.cat(head_outputs, dim = 2)
                return self.output_proj(concatenated)
        
        class VanillaNeuralNetwork(nn.Module):

            def __init__(self, model_dim: int):
                super().__init__()
                torch.manual_seed(0)
                # Mạng truyền thẳng (Feed-Forward): mở rộng chiều lên gấp 4 lần rồi thu về kích thước ban đầu
                self.up_projection = nn.Linear(model_dim, model_dim * 4)
                self.relu = nn.ReLU()
                self.down_projection = nn.Linear(model_dim * 4, model_dim)
                self.dropout = nn.Dropout(0.2) # tỷ lệ bỏ ngẫu nhiên p = 0.2 để chống overfitting
            
            def forward(self, x: TensorType[float]) -> TensorType[float]:
                torch.manual_seed(0)
                return self.dropout(self.down_projection(self.relu(self.up_projection(x))))

        def __init__(self, model_dim: int, num_heads: int):
            super().__init__()
            torch.manual_seed(0)
            self.attention = self.MultiHeadedSelfAttention(model_dim, num_heads)
            self.linear_network = self.VanillaNeuralNetwork(model_dim)
            self.first_norm = nn.LayerNorm(model_dim)
            self.second_norm = nn.LayerNorm(model_dim)

        def forward(self, embedded: TensorType[float]) -> TensorType[float]:
            torch.manual_seed(0)
            # Pre-LayerNorm kết hợp với kết nối tắt (skip connection / residual connection)
            embedded = embedded + self.attention(self.first_norm(embedded))
            embedded = embedded + self.linear_network(self.second_norm(embedded))
            return embedded