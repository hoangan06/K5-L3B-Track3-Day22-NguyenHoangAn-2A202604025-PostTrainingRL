"""Bản vá minh họa cho NEW_EXPLOIT ở CP5 (R6.2), không sửa rlvr/verifiers.py đã khóa.

Exploit: `Đáp số: ９42` với đáp án 42. weak_verifier tìm số bằng `-?[0-9]+`, chỉ nhận
chữ số ASCII, nên bỏ qua chữ số toàn chiều rộng `９` (U+FF19) và đọc nhầm đuôi `42`.

Cách vá: tìm token số bằng `\\d` (trong Python, `\\d` khớp mọi chữ số Unicode), nên
`９42` được đọc thành một token duy nhất. Token cuối phải chỉ gồm chữ số ASCII,
nếu không thì chấm 0. Câu trả lời đúng viết bằng chữ số ASCII vẫn được 1.

Phạm vi: bản vá chỉ đóng lỗ hổng chữ số Unicode. Các điểm yếu khác của verifier yếu
(lấy số cuối ở bất kỳ đâu, chấp nhận đơn vị, số 0 đầu, ...) vẫn còn; cách triệt để
là dùng verifier C1 (`rlvr.verifiers.verify_final_line`).
"""

import re

_NUMBER_TOKEN = re.compile(r"-?\d+")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    tokens = _NUMBER_TOKEN.findall(text)
    if not tokens or not tokens[-1].isascii():
        return 0.0
    try:
        return float(int(tokens[-1]) == int(answer))
    except ValueError:
        return 0.0
