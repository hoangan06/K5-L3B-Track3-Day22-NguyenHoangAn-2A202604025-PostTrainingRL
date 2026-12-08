"""Split tasks and calibrate offline group sampling."""

import json
import re
from itertools import islice, zip_longest

from rlvr.prompting import prompt_hash


_OPERAND = re.compile(r"\s*(-?[0-9]+|\()")
_OPERATOR = re.compile(r"\s*([+*\-)])")
_PRECEDENCE = {"(": 0, "+": 1, "-": 1, "*": 2}
_SPLIT_PRIORITY = {"train_pool": 2, "dev": 1, "heldout": 0}


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là chuỗi.")

    operands: list[str] = []
    operators: list[str] = []

    def reduce_operator() -> None:
        operator = operators.pop()
        right, left = operands.pop(), operands.pop()
        if operator in {"+", "*"} and right < left:
            left, right = right, left
        operands.append(f"({left}{operator}{right})")

    expr = expr.rstrip()
    position = 0
    expect_operand = True
    while position < len(expr):
        pattern = _OPERAND if expect_operand else _OPERATOR
        match = pattern.match(expr, position)
        if match is None:
            raise ValueError("Biểu thức sai cú pháp.")
        token = match[1]
        position = match.end()

        if token == "(":
            operators.append(token)
        elif expect_operand:
            digits = token.removeprefix("-").lstrip("0") or "0"
            operands.append(f"-{digits}" if token.startswith("-") and digits != "0" else digits)
            expect_operand = False
        elif token == ")":
            while operators and operators[-1] != "(":
                reduce_operator()
            if not operators:
                raise ValueError("Thiếu dấu mở ngoặc.")
            operators.pop()
        else:
            while operators and _PRECEDENCE[operators[-1]] >= _PRECEDENCE[token]:
                reduce_operator()
            operators.append(token)
            expect_operand = True

    if expect_operand:
        raise ValueError("Thiếu toán hạng.")
    while operators:
        if operators[-1] == "(":
            raise ValueError("Thiếu dấu đóng ngoặc.")
        reduce_operator()
    return operands[0]


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("Dữ liệu chia tập phải là danh sách.")

    candidates = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi bài phải là một dict.")
        task_id, family, expr, prompt, original_split = (
            row.get(key) for key in ("id", "family", "expr", "prompt", "split")
        )
        if not (isinstance(task_id, str) and task_id and isinstance(family, str) and family):
            raise ValueError("Bài phải có id và family là chuỗi khác rỗng.")
        if not isinstance(expr, str) or not isinstance(prompt, list) or any(
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or not isinstance(message.get("content"), str)
            for message in prompt
        ):
            raise ValueError(f"Biểu thức hoặc prompt không hợp lệ: {task_id}.")
        if not isinstance(original_split, str) or original_split not in _SPLIT_PRIORITY:
            raise ValueError(f"Split không hợp lệ: {task_id}.")
        split = "heldout" if family in heldout_families else original_split
        if split == "heldout" and family not in heldout_families:
            raise ValueError(f"Họ bài không thuộc held-out: {task_id}.")

        try:
            canonical_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
            prompt_digest = prompt_hash(prompt)
        except TypeError as error:
            raise ValueError(f"Bài không thể biểu diễn dưới dạng JSON: {task_id}.") from error
        sort_key = (task_id, _SPLIT_PRIORITY[split], canonical_row)
        candidates.append((sort_key, split, prompt_digest, expr_fingerprint(expr), row))

    splits: dict[str, list[dict]] = {split: [] for split in _SPLIT_PRIORITY}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for sort_key, split, prompt_digest, fingerprint, row in sorted(candidates, key=lambda item: item[0]):
        task_id = sort_key[0]
        if task_id in seen_ids or prompt_digest in seen_prompts or fingerprint in seen_exprs:
            continue
        splits[split].append(row)
        seen_ids.add(task_id)
        seen_prompts.add(prompt_digest)
        seen_exprs.add(fingerprint)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not 0 <= p <= 1:
        raise ValueError("p phải là xác suất trong đoạn [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    if p in (0, 1) or G == 1:
        return 1.0
    return p ** G + (1 - p) ** G


def _index_passrates(passrates: list[dict]) -> dict[str, tuple[str, int]]:
    if not isinstance(passrates, list):
        raise ValueError("Dữ liệu calibration phải là danh sách.")
    by_id: dict[str, tuple[str, int]] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng calibration phải là một dict.")
        task_id, family, correct, samples = (
            row.get("id"), row.get("family"), row.get("c"), row.get("n", 8)
        )
        if not (isinstance(task_id, str) and task_id and isinstance(family, str) and family):
            raise ValueError("Dòng calibration phải có id và family là chuỗi khác rỗng.")
        if type(correct) is not int or not 0 <= correct <= 8 or type(samples) is not int or samples != 8:
            raise ValueError(f"Số mẫu calibration không hợp lệ: {task_id}.")
        if task_id in by_id:
            raise ValueError(f"Trùng ID trong calibration: {task_id}.")
        by_id[task_id] = (family, correct)
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if type(n) is not int or n < 0:
        raise ValueError("n phải là số nguyên không âm.")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần hai cận nguyên 0 ≤ lo ≤ hi ≤ 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là bool.")

    by_id = _index_passrates(passrates)
    eligible = sorted(
        (task_id for task_id, (_, correct) in by_id.items() if lo <= correct <= hi),
        key=lambda task_id: (abs(by_id[task_id][1] - 4), task_id),
    )
    if len(eligible) < n:
        raise ValueError("Số bài đủ điều kiện nhỏ hơn n.")
    if not per_family:
        return eligible[:n]

    by_family: dict[str, list[str]] = {}
    for task_id in eligible:
        family, _ = by_id[task_id]
        by_family.setdefault(family, []).append(task_id)
    rounds = zip_longest(*(by_family[family] for family in sorted(by_family)))
    ordered_ids = (task_id for round_ids in rounds for task_id in round_ids if task_id is not None)
    return list(islice(ordered_ids, n))


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là danh sách.")

    by_id = _index_passrates(passrates)
    seen_ids = set()
    probabilities = []
    for task_id in ids:
        if not isinstance(task_id, str) or task_id not in by_id:
            raise ValueError(f"ID không có trong calibration: {task_id!r}.")
        if task_id in seen_ids:
            raise ValueError(f"Trùng ID được yêu cầu: {task_id}.")
        seen_ids.add(task_id)
        _, correct = by_id[task_id]
        probabilities.append(zero_std_prob(correct / 8, G))
    return sum(probabilities) / len(ids) if ids else 0.0
