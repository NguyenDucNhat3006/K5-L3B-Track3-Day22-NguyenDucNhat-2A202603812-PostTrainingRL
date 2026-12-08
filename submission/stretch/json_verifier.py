"""Verify a JSON response carrying an integer net quantity."""

import json

from rlvr.verifiers import verify_integer


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def verify_net_quantity(text: str, answer: str) -> float:
    if not isinstance(text, str):
        return 0.0
    try:
        result = json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(result, dict) or type(result.get("net_quantity")) is not int:
        return 0.0
    return verify_integer(str(result["net_quantity"]), answer)
