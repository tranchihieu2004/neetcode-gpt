import torch
from torchtyping import TensorType
from typing import Tuple

class Solution:
    def create_batches(
        self, 
        data: TensorType[int], 
        context_length: int, 
        batch_size: int
    ) -> Tuple[TensorType[int], TensorType[int]]:
        
        # 1. Cố định hạt giống ngẫu nhiên để kết quả luôn giống nhau
        torch.manual_seed(0)
        
        # 2. Tính vị trí bắt đầu tối đa hợp lệ để không bị tràn mảng
        max_start_index = len(data) - context_length
        
        # 3. Bốc ngẫu nhiên `batch_size` vị trí bắt đầu
        start_indices = torch.randint(low=0, high=max_start_index, size=(batch_size,))
        
        # 4. Tạo 2 danh sách rỗng để gom từng đoạn dữ liệu đầu vào (X) và đáp án (Y)
        x_list = []
        y_list = []
        
        # 5. Duyệt qua từng vị trí bắt đầu vừa bốc được
        for start in start_indices:
            # Cắt đoạn đầu vào dài `context_length`
            x_chunk = data[start : start + context_length]
            
            # Cắt đoạn đáp án dịch sang phải 1 vị trí
            y_chunk = data[start + 1 : start + 1 + context_length]
            
            # Đưa vào danh sách gom
            x_list.append(x_chunk)
            y_list.append(y_chunk)
            
        # 6. Xếp chồng các đoạn 1D thành một ma trận 2D (batch_size, context_length)
        X = torch.stack(x_list)
        Y = torch.stack(y_list)
        
        return X, Y