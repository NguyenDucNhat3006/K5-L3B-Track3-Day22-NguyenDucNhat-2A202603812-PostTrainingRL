"""Split tasks and calibrate offline group sampling."""

import json
import re
from collections import defaultdict, deque

from rlvr.prompting import prompt_hash


def _passrate_counts(rows):
    counts = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid calibration row")
        key, family, count = (row.get(field) for field in ("id", "family", "c"))
        samples = row.get("n", 8)
        if (not isinstance(key, str) or not key or key in counts
                or not isinstance(family, str) or not family
                or type(count) is not int or not 0 <= count <= 8
                or type(samples) is not int or samples != 8):
            raise ValueError("Invalid calibration row")
        counts[key] = count
    return counts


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
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("Expression must be a string")
    tokens = list(re.finditer(r"[0-9]+|[^\s]", expr))
    position = 0

    def peek():
        return tokens[position].group() if position < len(tokens) else ""

    def atom():
        nonlocal position
        token = peek()
        position += 1
        if token == "(":
            value = binary(1)
            if peek() != ")":
                raise ValueError("Expected closing parenthesis")
            position += 1
            return value
        if token == "-":
            if position >= len(tokens) or tokens[position - 1].end() != tokens[position].start():
                raise ValueError("A negative literal requires an adjacent sign")
            token = "-" + peek()
            position += 1
        if not re.fullmatch(r"-?[0-9]+", token):
            raise ValueError("Expected an integer literal")
        return str(int(token))

    def binary(minimum):
        nonlocal position
        precedence = {"+": 1, "-": 1, "*": 2}
        left = atom()
        while precedence.get(peek(), 0) >= minimum:
            op = peek()
            position += 1
            right = binary(precedence[op] + 1)
            if op in {"+", "*"}:
                left, right = sorted((left, right))
            left = f"({left}{op}{right})"
        return left

    value = binary(1)
    if position != len(tokens):
        raise ValueError("Unexpected expression token")
    return value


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
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    splits = {name: [] for name in ("train_pool", "dev", "heldout")}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    entries = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid task row")
        key, family, expr, prompt, original = (row.get(field) for field in
                                             ("id", "family", "expr", "prompt", "split"))
        if (not isinstance(key, str) or not key or not isinstance(family, str)
                or not family or not isinstance(expr, str) or not isinstance(prompt, list)
                or original not in ("train_pool", "dev", "heldout")):
            raise ValueError("Invalid task row")
        split = "heldout" if family in heldout_families else original
        if split == "heldout" and family not in heldout_families:
            raise ValueError("Unexpected held-out family")
        entries.append((key, priority[split], json.dumps(row, ensure_ascii=False, sort_keys=True),
                        split, prompt_hash(prompt), expr_fingerprint(expr), row))

    ids, prompts, fingerprints = set(), set(), set()
    for key, _, _, split, prompt, fingerprint, row in sorted(entries, key=lambda entry: entry[:3]):
        if key in ids or prompt in prompts or fingerprint in fingerprints:
            continue
        ids.add(key)
        prompts.add(prompt)
        fingerprints.add(fingerprint)
        splits[split].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if type(p) not in (int, float) or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("Invalid Bernoulli parameters")
    return float(p ** G + (1 - p) ** G)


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
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if (any(type(value) is not int for value in (n, lo, hi)) or n < 0
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Invalid selection parameters")
    counts = _passrate_counts(passrates)
    eligible = sorted((row for row in passrates if lo <= counts[row["id"]] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Too few eligible training tasks")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues = defaultdict(deque)
    for row in eligible:
        queues[row["family"]].append(row["id"])
    active = deque(queues[family] for family in sorted(queues))
    selected = []
    for _ in range(n):
        queue = active.popleft()
        selected.append(queue.popleft())
        if queue:
            active.append(queue)
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    zero_std_prob(0, G)
    counts = _passrate_counts(passrates)
    seen = set()
    probabilities = []
    for key in ids:
        if not isinstance(key, str) or key not in counts or key in seen:
            raise ValueError("Unknown or duplicate task ID")
        seen.add(key)
        probabilities.append(zero_std_prob(counts[key] / 8, G))
    return sum(probabilities) / len(probabilities) if probabilities else 0.0
