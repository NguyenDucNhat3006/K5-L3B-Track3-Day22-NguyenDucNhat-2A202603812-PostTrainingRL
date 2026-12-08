"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from math import ceil, comb
from random import Random
from statistics import mean

from rlvr.objectives import _finite


def _nonempty_string(value):
    return isinstance(value, str) and bool(value)


def _summary(groups, k_list):
    all_rows = [row for group in groups for row in group]
    regular = [[row for row in group if not row["greedy"]] for group in groups]
    return {
        **{f"pass_at_{k}": mean(pass_at_k(len(group), sum(row["correct"] for row in group), k)
                               for group in regular) for k in k_list},
        "greedy_accuracy": mean(row["correct"] for row in all_rows if row["greedy"]),
        "format_rate": mean(int(row["formatted"]) for row in all_rows),
        "truncation_rate": mean(int(row["truncated"]) for row in all_rows),
        "mean_length": mean(row["length"] for row in all_rows),
    }


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Invalid pass@k parameters")
    return 1.0 - comb(n - c, k) / comb(n, k)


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
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (not all(isinstance(values, dict) for values in (a, b, families)) or not a
            or a.keys() != b.keys() or a.keys() != families.keys()
            or type(iters) is not int or iters < 1 or type(seed) is not int
            or not all(_nonempty_string(key) and _nonempty_string(families[key])
                       and _finite(a[key]) and _finite(b[key]) for key in a)):
        raise ValueError("Invalid paired bootstrap inputs")
    strata = defaultdict(list)
    for key in sorted(a, key=lambda key: (families[key], key)):
        strata[families[key]].append(a[key] - b[key])
    rng = Random(seed)
    groups = list(strata.values())
    samples = sorted(
        sum(group[rng.randrange(len(group))] for group in groups for _ in group) / len(a)
        for _ in range(iters)
    )
    return (sum(value for group in groups for value in group) / len(a),
            samples[ceil(0.025 * iters) - 1], samples[ceil(0.975 * iters) - 1])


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
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if (not isinstance(rows, list) or not isinstance(k_list, (list, tuple, range))
            or any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("Invalid evaluation inputs")
    checkpoints = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if (not isinstance(row, dict)
                or any(not _nonempty_string(row.get(key)) for key in ("checkpoint", "id", "family"))
                or any(type(row.get(key)) is not bool for key in ("greedy", "formatted", "truncated"))
                or any(type(row.get(key)) is not int or row[key] < 0 for key in ("sample_idx", "correct", "length"))
                or row["correct"] > 1):
            raise ValueError("Invalid evaluation row")
        checkpoints[row["checkpoint"]][row["id"]].append(row)
    result = {}
    for checkpoint, tasks in sorted(checkpoints.items()):
        families = defaultdict(list)
        for group in tasks.values():
            family = group[0]["family"]
            greedy_count = sum(row["greedy"] for row in group)
            if (any(row["family"] != family for row in group) or greedy_count != 1
                    or len({row["sample_idx"] for row in group}) != len(group)
                    or len(group) - greedy_count < max(k_list, default=1)):
                raise ValueError("Invalid completion group")
            families[family].append(group)
        result[checkpoint] = _summary(tasks.values(), k_list)
        result[checkpoint]["by_family"] = {
            family: _summary(groups, k_list) for family, groups in sorted(families.items())
        }
    return result
