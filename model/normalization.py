import numpy as np
from numpy.typing import NDArray


class Solution:

  def forward(
      self,
      x: NDArray[np.float64],
      gamma: NDArray[np.float64],
      beta: NDArray[np.float64],
  ) -> NDArray[np.float64]:
    eps = 1e-5  # Hằng số nhỏ (0.00001) để tránh chia cho 0 khi phương sai bằng 0
    mean = np.mean(x)  # Tính trung bình cộng của toàn bộ vector 1D x (trả về số vô hướng)
    var = np.var(
        x
    )  # Tính phương sai của x (mặc định ddof=0, chia cho d chứ không phải d-1)

    x_hat = (x - mean) / np.sqrt(
        var + eps
    )  # Trừ mean và chia độ lệch chuẩn có cộng eps
    out = (
        gamma * x_hat + beta
    )  # Nhân theo từng phần tử với gamma rồi cộng beta

    return np.round(out, 5)  # Làm tròn kết quả tới 5 chữ số thập phân