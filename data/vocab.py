from typing import Dict, List, Tuple


class Solution:

  def build_vocab(self, text: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    # Lọc các ký tự duy nhất và sắp xếp theo thứ tự bảng mã
    chars = sorted(list(set(text)))

    # Tạo từ điển ánh xạ ký tự -> số nguyên và ngược lại
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    return stoi, itos

  def encode(self, text: str, stoi: Dict[str, int]) -> List[int]:
    # Chuyển từng ký tự trong chuỗi thành số nguyên tương ứng
    return [stoi[ch] for ch in text]

  def decode(self, ids: List[int], itos: Dict[int, str]) -> str:
    # Chuyển từng số nguyên về ký tự và nối thành chuỗi hoàn chỉnh
    return "".join([itos[i] for i in ids])