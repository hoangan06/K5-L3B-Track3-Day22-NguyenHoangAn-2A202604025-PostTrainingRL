"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import fmean

from .verifiers import verify_final_line, weak_verifier


def _completion_fields(row: dict) -> tuple[str, str, bool]:
    text, answer, truncated = (row.get(key) for key in ("text", "answer", "truncated"))
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        raise ValueError("Mỗi completion cần text và answer kiểu chuỗi, truncated kiểu bool.")
    return text, answer, truncated


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")
    negatives = weak_positives = strict_positives = 0
    for row in rows:
        if not isinstance(row, dict) or type(row.get("label")) is not bool:
            raise ValueError("Mỗi dòng phải là dict có label kiểu bool.")
        text, answer, truncated = _completion_fields(row)
        if not row["label"]:
            negatives += 1
            weak_positives += weak_verifier(text, answer) == 1.0
            strict_positives += verify_final_line(text, answer, truncated) == 1.0
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {"weak": weak_positives / negatives, "strict": strict_positives / negatives}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")

    tasks: dict[str, tuple[str, dict[int, float]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là một dict.")
        checkpoint, greedy = row.get("checkpoint"), row.get("greedy")
        if not isinstance(checkpoint, str) or type(greedy) is not bool:
            raise ValueError("checkpoint phải là chuỗi, greedy phải là bool.")
        if checkpoint != "dapo" or greedy:
            continue

        task_id, family, index = (row.get(key) for key in ("id", "family", "sample_idx"))
        if not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family:
            raise ValueError("ID và family phải là chuỗi khác rỗng.")
        if type(index) is not int or index < 0:
            raise ValueError("sample_idx phải là số nguyên không âm.")
        text, answer, truncated = _completion_fields(row)
        known_family, scores = tasks.setdefault(task_id, (family, {}))
        if known_family != family:
            raise ValueError(f"ID thuộc nhiều họ bài: {task_id}.")
        if index in scores:
            raise ValueError(f"Trùng sample_idx {index} cho ID {task_id}.")
        scores[index] = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)

    deltas_by_family: dict[str, list[float]] = defaultdict(list)
    for family, scores in tasks.values():
        deltas_by_family[family].append(fmean(scores.values()))
    return {family: fmean(deltas_by_family[family]) for family in sorted(deltas_by_family)}
