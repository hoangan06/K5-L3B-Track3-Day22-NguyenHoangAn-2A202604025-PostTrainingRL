"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from math import ceil, comb
from random import Random
from statistics import fmean

from .objectives import _is_finite_number


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("pass@k cần các số nguyên thỏa 1 ≤ k ≤ n và 0 ≤ c ≤ n.")
    if n - c < k:
        return 1.0
    total = comb(n, k)
    return (total - comb(n - c, k)) / total


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải là số nguyên dương và seed phải là số nguyên.")
    if not all(isinstance(values, dict) for values in (a, b, families)):
        raise ValueError("a, b và families phải là dict.")
    if not a or not (a.keys() == b.keys() == families.keys()):
        raise ValueError("a, b và families phải có cùng tập ID và có ít nhất một ID.")
    if any(not isinstance(key, str) or not key for key in a):
        raise ValueError("ID phải là chuỗi khác rỗng.")

    by_family: dict[str, list[float]] = defaultdict(list)
    for task_id in sorted(a):
        family = families[task_id]
        if not isinstance(family, str) or not family:
            raise ValueError(f"Tên họ bài không hợp lệ: {task_id}.")
        if not _is_finite_number(a[task_id]) or not _is_finite_number(b[task_id]):
            raise ValueError(f"Điểm phải là số hữu hạn: {task_id}.")
        by_family[family].append(a[task_id] - b[task_id])

    strata = [(len(by_family[family]), by_family[family]) for family in sorted(by_family)]
    original_mean = fmean(delta for _, deltas in strata for delta in deltas)
    rng = Random(seed)
    replicates = sorted(
        fmean(deltas[rng.randrange(size)] for size, deltas in strata for _ in range(size))
        for _ in range(iters)
    )
    return original_mean, replicates[ceil(0.025 * iters) - 1], replicates[ceil(0.975 * iters) - 1]


def _summarize_groups(groups: list[list[dict]], ks: tuple[int, ...]) -> dict:
    pass_scores = {k: [] for k in ks}
    greedy_scores = []
    formatted = truncated = length = total = 0

    for rows in groups:
        sampled = [row for row in rows if not row["greedy"]]
        greedy = [row for row in rows if row["greedy"]]
        if not sampled or len(greedy) != 1:
            raise ValueError("Mỗi checkpoint và ID cần ít nhất một mẫu thường và đúng một greedy.")
        correct = sum(row["correct"] for row in sampled)
        for k, scores in pass_scores.items():
            scores.append(pass_at_k(len(sampled), correct, k))
        greedy_scores.append(greedy[0]["correct"])
        for row in rows:
            formatted += row["formatted"]
            truncated += row["truncated"]
            length += row["length"]
            total += 1

    return {
        **{f"pass_at_{k}": fmean(scores) for k, scores in pass_scores.items()},
        "greedy_accuracy": fmean(greedy_scores),
        "format_rate": formatted / total,
        "truncation_rate": truncated / total,
        "mean_length": length / total,
    }


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")
    if (
        not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes, bytearray))
        or any(type(k) is not int or k < 1 for k in k_list)
        or len(set(k_list)) != len(k_list)
    ):
        raise ValueError("k_list phải là dãy số nguyên dương không trùng.")
    ks = tuple(k_list)
    checkpoints: dict[str, dict[str, dict[int, dict]]] = defaultdict(dict)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi completion phải là một dict.")
        checkpoint, family, task_id = (row.get(key) for key in ("checkpoint", "family", "id"))
        if any(not isinstance(value, str) or not value for value in (checkpoint, family, task_id)):
            raise ValueError("checkpoint, family và id phải là chuỗi khác rỗng.")
        index, correct, length = (row.get(key) for key in ("sample_idx", "correct", "length"))
        if (
            type(index) is not int or index < 0 or type(length) is not int or length < 0
            or type(correct) is not int or correct not in (0, 1)
            or any(type(row.get(key)) is not bool for key in ("greedy", "formatted", "truncated"))
        ):
            raise ValueError(f"Trường chấm completion không hợp lệ: {checkpoint}/{task_id}.")

        samples = checkpoints[checkpoint].setdefault(task_id, {})
        if index in samples:
            raise ValueError(f"Trùng sample_idx: {checkpoint}/{task_id}/{index}.")
        if samples and next(iter(samples.values()))["family"] != family:
            raise ValueError(f"Mỗi checkpoint và ID chỉ có một họ bài: {checkpoint}/{task_id}.")
        samples[index] = row

    summaries = {}
    for checkpoint, tasks in sorted(checkpoints.items()):
        groups = [list(samples.values()) for samples in tasks.values()]
        families: dict[str, list[list[dict]]] = defaultdict(list)
        for group in groups:
            families[group[0]["family"]].append(group)
        summaries[checkpoint] = _summarize_groups(groups, ks)
        summaries[checkpoint]["by_family"] = {
            family: _summarize_groups(groups_in_family, ks)
            for family, groups_in_family in sorted(families.items())
        }
    return summaries
