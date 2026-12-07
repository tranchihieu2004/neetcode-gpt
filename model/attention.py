import torch
import torch.nn as nn


class SingleHeadAttention(nn.Module):
    def __init__(self, embedding_dim: int, attention_dim: int):
        super().__init__()
        # Cố định seed ngẫu nhiên để trọng số khởi tạo giống nhau giữa các lần chạy
        torch.manual_seed(0)

        # Tạo 3 lớp chiếu tuyến tính (không dùng bias) để đổi vector đầu vào (embedding_dim)
        # sang không gian chú ý (attention_dim) cho Key, Query và Value
        self.key_gen = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.query_gen = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.value_gen = nn.Linear(embedding_dim, attention_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x có kích thước (B, T, E): B = số câu, T = số từ trong câu, E = embedding_dim

        # 1. Tạo ma trận Key, Query, Value; mỗi tensor có kích thước (B, T, attention_dim)
        keys = self.key_gen(x)
        queries = self.query_gen(x)
        values = self.value_gen(x)

        # Lấy độ dài chuỗi T (số lượng từ) và số chiều d_k của mỗi vector Key/Query
        seq_len = keys.shape[1]
        d_k = keys.shape[2]

        # 2. Tính tích vô hướng giữa Query và Key đã chuyển vị (đổi chiều 1 và 2 của keys:
        # (B, T, d_k) -> (B, d_k, T)), tạo bảng điểm kích thước (B, T, T),
        # rồi chia cho căn bậc hai của d_k để giữ điểm số ổn định, không bị quá lớn
        scores = (queries @ keys.transpose(1, 2)) / (d_k ** 0.5)

        # 3. Tạo mặt nạ nhân quả (causal mask) kích thước (T, T):
        # torch.triu(..., diagonal=1) đánh dấu True cho các vị trí phía trên đường chéo chính
        # (tức các từ ở tương lai so với từ hiện tại)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )

        # Gán -inf cho các vị trí bị mask (tương lai) để từ hiện tại không nhìn thấy từ sau
        scores = scores.masked_fill(causal_mask, float("-inf"))

        # 4. Đưa điểm số qua softmax theo chiều cuối (dim=-1, tức từng hàng) để đổi thành
        # trọng số xác suất (0.0 đến 1.0, tổng mỗi hàng = 1; các ô -inf thành 0.0)
        weights = torch.softmax(scores, dim=-1)

        # 5. Nhân trọng số (B, T, T) với values (B, T, attention_dim) để trộn nội dung các từ,
        # thu được tensor đầu ra kích thước (B, T, attention_dim), làm tròn 4 chữ số thập phân
        return torch.round(weights @ values, decimals=4)