"""Strict JSON object/array readers for evidence artifacts."""

from __future__ import annotations

import json
from typing import Any


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Object hook that makes duplicate keys evidence corruption, not parser order."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON object key {key!r}")
        out[key] = value
    return out


def _reject_nonstandard_json_constant(value: str) -> Any:
    raise ValueError(f"nonstandard JSON constant {value!r}")


def strict_json_loads(text: str) -> Any:
    """Parse strict evidence JSON; duplicate keys and nonstandard constants are invalid."""
    return json.loads(
        text,
        object_pairs_hook=_unique_json_object,
        parse_constant=_reject_nonstandard_json_constant,
    )


def strict_json_value_equal(left: Any, right: Any) -> bool:
    """Type-sensitive structural equality for two strict JSON values."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            strict_json_value_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            strict_json_value_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    return left == right


def strict_json_lines(text: str, label: str) -> list[Any]:
    rows = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(strict_json_loads(line))
        except ValueError as exc:
            raise ValueError(f"{label} line {line_number}: {exc}") from exc
    return rows
