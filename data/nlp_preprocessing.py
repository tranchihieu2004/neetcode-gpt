import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List


class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        # 1. Gộp tất cả câu tích cực và tiêu cực vào chung một danh sách
        sentences = positive + negative

        # 2. Lấy danh sách các từ khác nhau và sắp xếp theo bảng chữ cái
        words = set()
        for sentence in sentences:
            for word in sentence.split():
                words.add(word)
        vocab = sorted(words)

        # 3. Đánh số cho từng từ, bắt đầu từ 1 (số 0 để dành cho phần đệm padding)
        word_to_id = {}
        for index, word in enumerate(vocab):
            word_to_id[word] = index + 1

        # 4. Đổi mỗi câu thành một tensor chứa các ID của từ
        encoded_sentences = []
        for sentence in sentences:
            ids = [word_to_id[word] for word in sentence.split()]
            encoded_sentences.append(torch.tensor(ids))

        # 5. Đệm thêm số 0 vào các câu ngắn hơn để mọi câu có cùng độ dài
        padded = nn.utils.rnn.pad_sequence(encoded_sentences, batch_first=True)
        return padded