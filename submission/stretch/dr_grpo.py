"""Aggregate masked token losses with the Dr. GRPO fixed denominator."""

from rlvr.objectives import aggregate_loss


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if type(max_len) is not int or max_len < 1:
        raise ValueError("Expected a positive generation limit")
    token_mean = aggregate_loss(per_token, mask, "dapo")
    if not per_token:
        return 0.0
    if any(sum(flags) > max_len for flags in mask):
        raise ValueError("Active tokens exceed the generation limit")
    return token_mean * sum(map(sum, mask)) / (len(per_token) * max_len)
