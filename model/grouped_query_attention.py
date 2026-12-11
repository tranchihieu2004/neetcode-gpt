import torch
import torch.nn as nn
from torchtyping import TensorType


class GroupedQueryAttention(nn.Module):

    def __init__(self, model_dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        # Cố định hạt giống ngẫu nhiên (seed) để đảm bảo kết quả khởi tạo trọng số đồng nhất khi chấm bài
        torch.manual_seed(0)

        self.num_heads = num_heads  # Tổng số đầu Query (h)
        self.num_kv_heads = num_kv_heads  # Số nhóm đầu Key/Value (g)
        self.head_dim = (
            model_dim // num_heads
        )  # Số chiều đặc trưng của mỗi đầu chú ý

        # Lớp chiếu Q giữ nguyên đầy đủ số đầu (num_heads * head_dim = model_dim)
        self.q_proj = nn.Linear(
            model_dim, num_heads * self.head_dim, bias=False
        )

        # Lớp chiếu K và V chỉ tạo ra num_kv_heads đầu -> Tiết kiệm bộ nhớ KV-Cache theo tỷ lệ (g / h)
        self.k_proj = nn.Linear(
            model_dim, num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            model_dim, num_kv_heads * self.head_dim, bias=False
        )

        # Lớp chiếu tuyến tính cuối cùng để tổng hợp thông tin từ tất cả các đầu về lại model_dim
        self.output_proj = nn.Linear(
            num_heads * self.head_dim, model_dim, bias=False
        )

    def forward(self, x: TensorType[float]) -> TensorType[float]:
        # Lấy kích thước đầu vào:
        # B: batch_size (số câu), T: seq_len (số từ), D: model_dim (số chiều mỗi từ)
        B, T, D = x.shape

        # 1. Chiếu x thành Q, K, V, sau đó tách thành các đầu riêng biệt (.view)
        # và hoán đổi chiều đầu chú ý lên vị trí số 1 (.transpose) để tính toán song song:
        # - q có shape: (B, num_heads, T, head_dim)
        # - k, v có shape: (B, num_kv_heads, T, head_dim)
        q = (
            self.q_proj(x)
            .view(B, T, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(B, T, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(B, T, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        # 2. Mở rộng (nhân bản) các đầu K và V để khớp với số lượng đầu của Q
        # Tính số lượng đầu Q dùng chung một cặp K, V (kích thước mỗi nhóm)
        repeats = self.num_heads // self.num_kv_heads

        # Lặp lại từng đầu K, V dọc theo chiều heads (dim=1): ví dụ [K0, K1] -> [K0, K0, K1, K1]
        # Shape sau khi mở rộng: (B, num_heads, T, head_dim)
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)

        # 3. Tính Scaled Dot-Product Attention kèm mặt nạ nhân quả (Causal Mask)
        # Nhân ma trận Q với K chuyển vị và chia cho căn bậc hai của head_dim để ổn định gradient/softmax
        # scores có shape: (B, num_heads, T, T)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)

        # Tạo ma trận tam giác dưới toàn số 1 (giữ lại quá khứ & hiện tại), phần tam giác trên bằng 0 (tương lai)
        mask = torch.tril(torch.ones(T, T, device=x.device))

        # Thay thế các vị trí tương lai (mask == 0) bằng âm vô cực (-inf) để ngăn từ hiện tại nhìn thấy từ sau
        scores = scores.masked_fill(mask == 0, float("-inf"))

        # Chuyển đổi điểm số thành phân phối xác suất (tổng mỗi hàng bằng 1; các ô -inf thành 0)
        weights = torch.softmax(scores, dim=-1)

        # 4. Nhân trọng số chú ý với V, đưa các đầu về lại thứ tự ban đầu và gộp (concatenate) thành 1 vector
        # (weights @ v): (B, num_heads, T, head_dim)
        # -> transpose(1, 2): (B, T, num_heads, head_dim)
        # -> contiguous().view(B, T, -1): (B, T, model_dim)
        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, -1)

        # 5. Đưa qua lớp chiếu đầu ra (output_proj) và làm tròn đến 4 chữ số thập phân theo yêu cầu đề bài
        return torch.round(self.output_proj(out), decimals=4)