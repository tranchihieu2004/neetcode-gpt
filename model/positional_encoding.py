import numpy as np
from numpy.typing import NDArray


class Solution:
    def get_positional_encoding(self, seq_len: int, d_model: int) -> NDArray[np.float64]:
        # Tạo vector cột vị trí (seq_len, 1) chứa các chỉ số từ 0 đến seq_len - 1
        positions = np.arange(seq_len, dtype=np.float64)[:, np.newaxis]

        # Tạo vector hàng chỉ số chiều chẵn (1, ceil(d_model / 2)) theo bước nhảy 2: 0, 2, 4, ...
        dim_indices = np.arange(0, d_model, 2, dtype=np.float64)[np.newaxis, :]

        # Tính mẫu số chuẩn hóa bước sóng: 10000^(2i / d_model)
        div_term = np.power(10000.0, dim_indices / d_model)

        # Broadcasting tạo ma trận góc pha kích thước (seq_len, số chiều chẵn)
        angles = positions / div_term

        # Khởi tạo ma trận mã hóa vị trí ban đầu toàn số 0
        pe = np.zeros((seq_len, d_model), dtype=np.float64)

        # Gán giá trị sin vào các cột chẵn (0, 2, 4, ...)
        pe[:, 0::2] = np.sin(angles)

        # Xử lý an toàn khi d_model lẻ (số cột lẻ ít hơn số cột chẵn 1 cột)
        cos_cols = pe[:, 1::2].shape[1]

        # Gán giá trị cos vào các cột lẻ (1, 3, 5, ...)
        pe[:, 1::2] = np.cos(angles[:, :cos_cols])

        # Làm tròn kết quả đến 5 chữ số thập phân
        return np.round(pe, 5)