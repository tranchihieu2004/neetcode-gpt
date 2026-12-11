import torch
import torch.nn as nn
import torch.nn.functional as F

class Solution:
    def train(self, model: nn.Module, data: torch.Tensor, epochs: int, context_length: int, batch_size: int, lr: float) -> float:
        # 1. Khởi tạo bộ tối ưu hóa (Optimizer) AdamW để cập nhật trọng số của mô hình với tốc độ học lr
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

        # 2. Vòng lặp huấn luyện (mỗi lần lặp lấy ngẫu nhiên 1 batch để cập nhật trọng số)
        for epoch in range(epochs):
            # Cố định seed theo từng vòng lặp để kết quả ngẫu nhiên giống nhau mỗi lần chạy (tính tái lập)
            torch.manual_seed(epoch)
            
            # Chọn ngẫu nhiên `batch_size` vị trí bắt đầu trong dữ liệu `data`
            # Trừ đi `context_length` để đảm bảo khi cắt chuỗi không bị vượt quá độ dài của `data`
            ix = torch.randint(len(data) - context_length, (batch_size,))
            
            # Tạo batch dữ liệu đầu vào `x` gồm `batch_size` chuỗi, mỗi chuỗi dài `context_length`
            x = torch.stack([data[i : i + context_length] for i in ix])
            
            # Tạo nhãn mục tiêu `y`: dịch sang phải 1 vị trí so với `x` (dùng để dạy mô hình đoán token tiếp theo)
            y = torch.stack([data[i + 1 : i + 1 + context_length] for i in ix])

            # 3. Lan truyền xuôi (Forward pass): đưa `x` qua mô hình để lấy kết quả dự đoán thô (logits)
            logits = model(x)
            
            # Lấy kích thước của logits: B (batch_size), T (context_length), C (kích thước bộ từ vựng / vocab_size)
            B, T, C = logits.shape
            
            # Tính hàm mất mát Cross-Entropy:
            # Gộp chiều B và T thành (B * T) vì F.cross_entropy yêu cầu đầu vào 2D (N, C) và nhãn 1D (N)
            loss = F.cross_entropy(logits.view(B * T, C), y.view(B * T))

            # 4. Lan truyền ngược (Backward pass) & Cập nhật trọng số:
            optimizer.zero_grad()  # Xóa gradient cũ từ bước trước để tránh bị cộng dồn
            loss.backward()        # Tính đạo hàm (gradient) của hàm mất mát theo các tham số mô hình
            optimizer.step()       # Cập nhật lại trọng số của mô hình dựa trên gradient vừa tính

        # 5. Trả về giá trị loss ở bước huấn luyện cuối cùng (đã làm tròn 4 chữ số thập phân)
        return round(loss.item(), 4)