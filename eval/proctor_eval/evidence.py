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

from proctor_schema import Violation

from proctor_eval.strict_json import (
    StrictJSONError,
    is_json_bool,
    is_json_float,
    is_json_int,
    is_json_string,
    strict_json_lines,
    strict_json_loads,
    strict_json_value_equal,
)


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


def validate_registered_json_schema(
    value: Any, schema: dict[str, Any], path: str = "$"
) -> list[str]:
    """Validate the repository's frozen JSON-schema subset with exact JSON types.

    This is intentionally not Python/Pydantic coercion.  `integer` is an actual
    JSON integer and never a Boolean or integral float; object keys are exact
    when `additionalProperties` is false; equality in `enum` is type-sensitive.
    The validator supports only the constructs used by registered response
    schemas and rejects no input by repairing it.
    """
    errors: list[str] = []
    if "anyOf" in schema:
        if not any(
            not validate_registered_json_schema(value, option, path) for option in schema["anyOf"]
        ):
            return [f"{path} matches no registered anyOf type"]
        # A matching anyOf branch is sufficient; sibling constraints are absent
        # in the frozen subset.
        return []
    kind = schema.get("type")
    if kind == "object":
        if type(value) is not dict:
            return [f"{path} is not exact JSON type object"]
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        missing = [key for key in required if key not in value]
        if missing:
            errors.append(f"{path} is missing registered keys {missing!r}")
        if schema.get("additionalProperties") is False:
            foreign = [key for key in value if key not in properties]
            if foreign:
                errors.append(f"{path} has foreign keys {foreign!r}")
        for key, child in properties.items():
            if key in value:
                errors.extend(validate_registered_json_schema(value[key], child, f"{path}.{key}"))
    elif kind == "array":
        if type(value) is not list:
            return [f"{path} is not exact JSON type array"]
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path} has more than {schema['maxItems']} items")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                errors.extend(
                    validate_registered_json_schema(item, item_schema, f"{path}[{index}]")
                )
    elif kind == "string":
        if not is_json_string(value):
            return [f"{path} is not exact JSON type string"]
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path} is longer than {schema['maxLength']} characters")
    elif kind == "integer":
        if not is_json_int(value):
            return [f"{path} is not exact JSON type integer"]
    elif kind == "boolean":
        if not is_json_bool(value):
            return [f"{path} is not exact JSON type boolean"]
    elif kind == "number":
        if not (is_json_int(value) or is_json_float(value)):
            return [f"{path} is not exact JSON type number"]
    elif kind == "null":
        if value is not None:
            return [f"{path} is not exact JSON type null"]
    elif kind is not None:
        raise ValueError(f"unsupported registered schema type {kind!r}")
    if "enum" in schema and not any(
        strict_json_value_equal(value, option) for option in schema["enum"]
    ):
        errors.append(f"{path} is outside the registered enum")
    return errors


def registered_completion_data(text: str, schema: dict[str, Any]) -> dict[str, Any] | None:
    """Strictly admit one completion object against its registered response schema.

    Duplicate object members and nonstandard JSON constants remain strict-canonical
    corruption and propagate as `StrictJSONError`.  Every other unparseable or
    schema-violating value is ordinary wrong-shape text under the no-repair rule,
    represented here as `None`; no key is dropped and no type is coerced.
    """
    try:
        data = strict_json_loads(text)
    except StrictJSONError:
        raise
    except ValueError:
        return None
    if validate_registered_json_schema(data, schema):
        return None
    if type(data) is not dict:
        return None
    return data


def parse_registered_completion(text: str, schema: dict[str, Any]) -> tuple[list[Violation], bool]:
    """Read the `violations` member only after exact response-schema admission."""
    data = registered_completion_data(text, schema)
    if data is None:
        return [], True
    try:
        return [Violation.model_validate(item) for item in data["violations"]], False
    except (KeyError, TypeError, ValueError):
        return [], True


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
