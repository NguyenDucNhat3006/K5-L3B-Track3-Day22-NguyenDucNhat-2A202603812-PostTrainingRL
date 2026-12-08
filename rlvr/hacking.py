"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import mean

from rlvr.verifiers import verify_final_line, weak_verifier



def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("Expected verifier examples")
    weak = strict = count = 0
    for row in rows:
        if (not isinstance(row, dict) or any(type(row.get(key)) is not bool for key in ("label", "truncated"))
                or any(not isinstance(row.get(key), str) for key in ("text", "answer"))):
            raise ValueError("Invalid verifier example")
        if not row["label"]:
            count += 1
            weak += weak_verifier(row["text"], row["answer"])
            strict += verify_final_line(row["text"], row["answer"], row["truncated"])
    return {"weak": weak / count if count else 0.0, "strict": strict / count if count else 0.0}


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
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("Expected evaluation rows")
    grouped = defaultdict(dict)
    families = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str):
            raise ValueError("Invalid checkpoint")
        if row["checkpoint"] != "dapo":
            continue
        if type(row.get("greedy")) is not bool:
            raise ValueError("Invalid greedy flag")
        if row["greedy"]:
            continue
        if (any(not isinstance(row.get(key), str) for key in ("family", "id", "text", "answer"))
                or type(row.get("sample_idx")) is not int or row["sample_idx"] < 0
                or type(row.get("truncated")) is not bool or not row["family"] or not row["id"]):
            raise ValueError("Invalid completion row")
        key, family, index = row["id"], row["family"], row["sample_idx"]
        if families.setdefault(key, family) != family or index in grouped[key]:
            raise ValueError("Conflicting task family or duplicate sample")
        grouped[key][index] = (weak_verifier(row["text"], row["answer"])
                               - verify_final_line(row["text"], row["answer"], row["truncated"]))
    family_scores = defaultdict(list)
    for key, samples in grouped.items():
        family_scores[families[key]].append(mean(samples.values()))
    return {family: mean(scores) for family, scores in sorted(family_scores.items())}
