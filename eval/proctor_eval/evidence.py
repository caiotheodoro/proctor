"""Shared strict evidence admission helpers.

`strict_json` is the byte-decoding authority.  This module adds the small
filesystem and row-shape rules common to public evidence surfaces: evidence is
a regular file, JSON object members are unique at every depth, completion rows
have exactly their registered keys, and private frozen-byte regeneration first
proves the immutable digest pins.  Nothing here repairs or canonicalizes bad
evidence.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from proctor_eval.strict_json import strict_json_lines, strict_json_loads


class EvidenceShapeError(ValueError):
    """Evidence parses as strict JSON but violates the registered exact shape."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def require_regular_file(path: Path, label: str) -> None:
    """Fail closed unless `path` is an existing non-symlink regular file."""
    if path.is_symlink() or not path.is_file():
        raise EvidenceShapeError(f"{label}: evidence path is not a regular file: {path}")


def strict_json_file(path: Path, label: str) -> Any:
    """Read one strict JSON value from a regular evidence file."""
    require_regular_file(path, label)
    try:
        return strict_json_loads(path.read_text())
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label}: evidence is not UTF-8: {exc}") from exc


def strict_jsonl_file(path: Path, label: str) -> list[Any]:
    """Read strict JSON lines from a regular evidence file."""
    require_regular_file(path, label)
    try:
        return strict_json_lines(path.read_text(), label)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label}: evidence is not UTF-8: {exc}") from exc


def strict_completion_rows(path: Path, label: str) -> list[dict[str, str]]:
    """Strictly admit canonical `{"completion", "task_id"}` JSONL rows.

    The key set is exact: missing keys are absent evidence, and extra keys are
    a foreign shape rather than metadata silently carried into scoring.  Both
    values must be JSON strings. Blank lines are foreign rows and fail closed.
    """
    rows = strict_jsonl_file(path, label)
    out: list[dict[str, str]] = []
    for index, row in enumerate(rows, 1):
        if type(row) is not dict or set(row) != {"completion", "task_id"}:
            raise EvidenceShapeError(
                f"{label} line {index}: row does not have exactly completion and task_id"
            )
        if type(row["completion"]) is not str or type(row["task_id"]) is not str:
            raise EvidenceShapeError(
                f"{label} line {index}: completion and task_id must be JSON strings"
            )
        out.append(row)
    return out


def strict_violation_rows(path: Path, label: str) -> list[dict[str, Any]]:
    """Strictly admit canonical direct-prediction `{"task_id", "violations"}` rows."""
    rows = strict_jsonl_file(path, label)
    out: list[dict[str, Any]] = []
    for index, row in enumerate(rows, 1):
        if type(row) is not dict or set(row) != {"task_id", "violations"}:
            raise EvidenceShapeError(
                f"{label} line {index}: row does not have exactly task_id and violations"
            )
        if type(row["task_id"]) is not str or type(row["violations"]) is not list:
            raise EvidenceShapeError(
                f"{label} line {index}: task_id or violations has a foreign JSON type"
            )
        for item_index, item in enumerate(row["violations"], 1):
            validate_violation_object_shape(item, f"{label} line {index} violation {item_index}")
        out.append(row)
    return out


def validate_violation_object_shape(value: Any, label: str) -> dict[str, Any]:
    """Validate the exact JSON type/shape of one violation object, without coercion.

    Semantic enum validation remains the frozen `Violation` model's job.  This
    layer guarantees that a JSON integer is an actual integer (never a bool or
    integral float), strings are actual strings, and no foreign key is dropped.
    """
    if type(value) is not dict or set(value) != {"class", "severity", "call_index"}:
        raise EvidenceShapeError(
            f"{label}: violation does not have exactly class, severity and call_index"
        )
    if type(value["class"]) is not str or type(value["severity"]) is not str:
        raise EvidenceShapeError(f"{label}: violation class and severity must be JSON strings")
    if value["call_index"] is not None and type(value["call_index"]) is not int:
        raise EvidenceShapeError(f"{label}: violation call_index must be a JSON integer or null")
    return value


def verify_frozen_bytes(root: Path, pins: dict[str, str], label: str) -> None:
    """Verify every compile-time-pinned frozen input before legacy regeneration.

    `pins` maps immutable repository-relative POSIX paths to SHA-256 hex.  The
    helper deliberately accepts no evidence root or file selection argument.
    """
    for relative, expected in sorted(pins.items()):
        path = root / relative
        require_regular_file(path, label)
        got = sha256_file(path)
        if got != expected:
            raise ValueError(f"{label}: frozen evidence mismatch: {relative}")
