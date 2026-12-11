import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution:
    def generate(self, model, new_chars: int, context: TensorType[int], context_length: int, int_to_char: dict) -> str:
        # 1. Crop context to context_length if it exceeds it: context[:, -context_length:]
        # 2. Run model(context) -> take last position's logits -> apply softmax(dim=-1)
        # 3. Sample next token with torch.multinomial(probs, 1, generator=generator)
        # 4. Append sampled token to context with torch.cat
        # 5. Map token to character using int_to_char and accumulate result
        # Do not alter the fixed code below — it ensures reproducible test output.

        res = [] # Danh sách lưu các ký tự mới được sinh ra
        generator = torch.manual_seed(0)
        initial_state = generator.get_state()
        
        for i in range(new_chars):
            # 1. Cắt ngữ cảnh nếu độ dài vượt quá context_length
            if len(context.T) > context_length:
                context = context[:, -context_length:]
                
            # 2. Chạy mô hình -> lấy logits ở vị trí cuối cùng -> tính xác suất bằng softmax
            prediction = model(context) # kích thước: (B, T, vocab_size)
            last_time_step = prediction[:, -1, :] # kích thước: (B, vocab_size)
            probabilities = nn.functional.softmax(last_time_step, dim=-1) # kích thước: (B, vocab_size)
            
            # 3. Lấy mẫu token tiếp theo (truyền kèm generator như yêu cầu của đề)
            next_char = torch.multinomial(probabilities, 1, generator=generator)
            
            # Khôi phục lại trạng thái generator (giữ nguyên dòng cố định của đề bài)
            generator.set_state(initial_state)
            
            # 4. Nối token mới vào cuối chuỗi context
            context = torch.cat((context, next_char), dim=-1)
            
            # 5. Chuyển ID token thành ký tự tương ứng và lưu vào danh sách kết quả
            res.append(int_to_char[next_char.item()])

        # Ghép danh sách các ký tự thành chuỗi hoàn chỉnh và trả về
        return ''.join(res)