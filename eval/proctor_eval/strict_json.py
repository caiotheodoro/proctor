"""Strict JSON object/array readers for evidence artifacts."""

from __future__ import annotations

import json
from typing import Any


class StrictJSONError(ValueError):
    """Evidence bytes violate the canonical strict JSON admission rules."""


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Object hook that makes duplicate keys evidence corruption, not parser order."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise StrictJSONError(f"duplicate JSON object key {key!r}")
        out[key] = value
    return out


def _reject_nonstandard_json_constant(value: str) -> Any:
    raise StrictJSONError(f"nonstandard JSON constant {value!r}")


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
    if type(left) is dict:
        return left.keys() == right.keys() and all(
            strict_json_value_equal(left[key], right[key]) for key in left
        )
    if type(left) is list:
        return len(left) == len(right) and all(
            strict_json_value_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    return left == right


# Type-exact JSON schema algebra.  These predicates are deliberately the only
# comparator-evidence numeric/boolean type authority: Python's numeric tower is
# not JSON typing, so `1`, `1.0` and `True` are distinct evidence values.
def is_json_int(value: Any) -> bool:
    """True only for an actual JSON integer, never a bool or integral float."""
    return type(value) is int


def is_json_float(value: Any) -> bool:
    """True only for an actual JSON floating-point number."""
    return type(value) is float


def is_json_bool(value: Any) -> bool:
    """True only for an actual JSON boolean."""
    return type(value) is bool


def is_json_string(value: Any) -> bool:
    """True only for an actual JSON string."""
    return type(value) is str


def exact_object_keys(value: Any, keys: set[str]) -> bool:
    """True when value is an object with exactly `keys`; never a subset match."""
    return type(value) is dict and set(value) == keys


_JSON_TYPE_CHECKERS = {
    "int": is_json_int,
    "float": is_json_float,
    "bool": is_json_bool,
    "string": is_json_string,
    "null": lambda value: value is None,
    "object": lambda value: type(value) is dict,
    "array": lambda value: type(value) is list,
    "any": lambda value: True,
}


def validate_json_type(value: Any, kinds: str | tuple[str, ...], path: str) -> list[str]:
    """Validate a scalar/container JSON type exactly and return audit errors."""
    accepted = (kinds,) if isinstance(kinds, str) else kinds
    if any(_JSON_TYPE_CHECKERS[kind](value) for kind in accepted):
        return []
    want = "/".join(accepted)
    strict_name = "floating-point" if want == "float" else want
    return [f"{path} is not exact JSON type {want} (strict {strict_name} value)"]


def validate_json_schema(value: Any, schema: Any, path: str = "$") -> list[str]:
    """Central fail-closed exact-type/exact-key validator for evidence JSON.

    A dict schema means exact object keys plus recursively typed fields.  A
    one-element list schema means every array element recursively satisfies that
    schema.  A string schema is one of the exact JSON types above; a tuple of
    strings is a type union, and a tuple of schema objects is a shape union used
    only for explicitly versioned session rows.  No coercion, parsing, repair,
    defaulting, or numeric-tower equality occurs here.
    """
    if isinstance(schema, dict):
        if not exact_object_keys(value, set(schema)):
            return [f"{path} does not have exactly the registered object keys; foreign shape"]
        errors: list[str] = []
        assert isinstance(value, dict)
        for key, child_schema in schema.items():
            errors.extend(validate_json_schema(value[key], child_schema, f"{path}.{key}"))
        return errors
    if isinstance(schema, list):
        if len(schema) != 1:
            raise ValueError("array schema must contain exactly one element schema")
        if type(value) is not list:
            return [f"{path} is not exact JSON type array"]
        errors = []
        for index, item in enumerate(value):
            errors.extend(validate_json_schema(item, schema[0], f"{path}[{index}]"))
        return errors
    if isinstance(schema, str):
        return validate_json_type(value, schema, path)
    if isinstance(schema, tuple):
        if all(isinstance(kind, str) for kind in schema):
            return validate_json_type(value, schema, path)
        if any(not validate_json_schema(value, option, path) for option in schema):
            return []
        return [f"{path} matches no registered exact object shape"]
    raise ValueError(f"unsupported exact JSON schema {schema!r}")


def strict_json_scalar_equal(left: Any, right: Any) -> bool:
    """Type-exact equality for JSON scalars; containers must use structural equality."""
    if type(left) is not type(right):
        return False
    if isinstance(left, (dict, list)):
        raise TypeError("strict_json_scalar_equal does not accept containers")
    return left == right


def strict_json_int_equal(value: Any, expected: int) -> bool:
    """Type-exact integer equality without Python numeric-tower coercion."""
    return is_json_int(value) and strict_json_scalar_equal(value, expected)


def strict_json_lines(text: str, label: str) -> list[Any]:
    rows = []
    for line_number, line in enumerate(text.splitlines(), 1):
        try:
            rows.append(strict_json_loads(line))
        except StrictJSONError as exc:
            raise StrictJSONError(f"{label} line {line_number}: {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"{label} line {line_number}: {exc}") from exc
    return rows
