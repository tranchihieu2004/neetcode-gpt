from typing import Optional, Tuple
import torch
import torch.nn as nn


class KVCache:

    def __init__(self):
        self.cache_k: Optional[torch.Tensor] = (
            None  # (batch, seq_len, model_dim)
        )
        self.cache_v: Optional[torch.Tensor] = None

    def update(
        self, new_k: torch.Tensor, new_v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Nếu là lần gọi đầu tiên (cache đang trống), khởi tạo cache bằng tensor mới
        if self.cache_k is None:
            self.cache_k = new_k
            self.cache_v = new_v
        else:
            # Nếu đã có dữ liệu cũ, nối thêm K và V mới vào sau cùng dọc theo chiều chuỗi (dim=1)
            self.cache_k = torch.cat([self.cache_k, new_k], dim=1)
            self.cache_v = torch.cat([self.cache_v, new_v], dim=1)

        # Trả về toàn bộ bộ nhớ đệm K và V đã cập nhật
        return self.cache_k, self.cache_v

    def clear(self):
        self.cache_k = None
        self.cache_v = None


class CachedAttention(nn.Module):

    def __init__(self, model_dim: int):
        super().__init__()
        torch.manual_seed(0)
        self.q_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.k_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.v_proj = nn.Linear(model_dim, model_dim, bias=False)

    def forward(
        self, x: torch.Tensor, kv_cache: Optional[KVCache] = None
    ) -> Tuple[torch.Tensor, KVCache]:
        # 1. Chiếu đầu vào x (batch, new_seq_len, model_dim) thành Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Nếu chưa có kv_cache (lần chạy đầu), khởi tạo một KVCache mới
        if kv_cache is None:
            kv_cache = KVCache()

        # 3. Cập nhật K, V mới vào cache và lấy ra toàn bộ K, V từ đầu câu đến hiện tại
        # full_k, full_v có kích thước: (batch, total_seq_len, model_dim)
        full_k, full_v = kv_cache.update(k, v)

        # 4. Tính điểm chú ý tích vô hướng có chia tỷ lệ (Scaled Dot-Product Attention)
        # Lấy căn bậc hai của model_dim để chuẩn hóa (tránh giá trị quá lớn trước khi qua Softmax)
        d_k = q.size(-1)
        # scores có kích thước: (batch, new_seq_len, total_seq_len)
        scores = torch.matmul(q, full_k.transpose(-2, -1)) / (d_k**0.5)

        # 5. Áp dụng mặt nạ nhân quả (Causal Mask) có tính đến phần bù (offset) của các token đã lưu
        new_seq_len = q.size(1)  # Số lượng token mới vừa đưa vào
        total_seq_len = full_k.size(
            1
        )  # Tổng số token (cũ trong cache + mới đưa vào)
        past_len = (
            total_seq_len - new_seq_len
        )  # Số lượng token cũ đã có sẵn trong cache (offset)

        # Tạo bảng chỉ số hàng (vị trí các token mới) và cột (vị trí toàn bộ token)
        # Vị trí thực tế của token mới thứ i là (past_len + i)
        row_idx = torch.arange(new_seq_len, device=x.device).unsqueeze(
            1
        )  # (new_seq_len, 1)
        col_idx = torch.arange(total_seq_len, device=x.device).unsqueeze(
            0
        )  # (1, total_seq_len)

        # Che (True) tất cả các cột j nằm ở tương lai (tức là j > past_len + i)
        causal_mask = col_idx > (past_len + row_idx)
        scores = scores.masked_fill(causal_mask, float("-inf"))

        # Tính trọng số chú ý bằng Softmax và nhân với full_v
        attn_weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, full_v)

        # 6. Làm tròn kết quả đầu ra (theo đúng yêu cầu "rounded output" của đề bài) và trả về cùng kv_cache
        rounded_output = torch.round(output, decimals=4)
        return rounded_output, kv_cache
