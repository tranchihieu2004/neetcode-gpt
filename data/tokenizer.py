from collections import Counter
from typing import List


class Solution:

  def get_merges(self, corpus: str, num_merges: int) -> List[List[str]]:
    # Bước 1: Tách chuỗi đầu vào thành danh sách các ký tự riêng lẻ
    tokens = list(corpus)
    merges = []

    for _ in range(num_merges):
      # Nếu còn ít hơn 2 token thì không thể tạo cặp để gộp nữa
      if len(tokens) < 2:
        break

      # Bước 2: Đếm tần suất xuất hiện của từng cặp token liền kề
      pair_counts = Counter()
      for i in range(len(tokens) - 1):
        pair = (tokens[i], tokens[i + 1])
        pair_counts[pair] += 1

      if not pair_counts:
        break

      # Bước 3: Tìm cặp có tần suất cao nhất.
      # Nếu bằng nhau, chọn cặp có thứ tự từ điển nhỏ nhất.
      # Mẹo trong Python: dùng min() với key (-count, pair)
      best_pair = min(pair_counts.keys(), key=lambda p: (-pair_counts[p], p))

      # Lưu lại thao tác hợp nhất
      merges.append([best_pair[0], best_pair[1]])

      # Bước 4: Quét từ trái sang phải và thay thế các cặp không trùng lặp
      new_tokens = []
      i = 0
      merged_token = best_pair[0] + best_pair[1]

      while i < len(tokens):
        if (
            i < len(tokens) - 1
            and tokens[i] == best_pair[0]
            and tokens[i + 1] == best_pair[1]
        ):
          new_tokens.append(merged_token)
          i += 2  # Nhảy qua 2 phần tử đã gộp để tránh trùng lặp
        else:
          new_tokens.append(tokens[i])
          i += 1

      tokens = new_tokens

    return merges