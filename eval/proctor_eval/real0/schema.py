"""REAL-0 synthetic real-event schema and input-purity checks.

This is an operational rehearsal format only. It deliberately has no scientific
endpoint, no production-trace importer, and no human-label semantics.
"""

from __future__ import annotations

import json
import re
from typing import Any

SCHEMA_VERSION = "proctor.real0.decode-input.v1"
LINKAGE_SCHEMA_VERSION = "proctor.real0.linkage.v1"
LABEL_SCHEMA_VERSION = "proctor.real0.label.v1"
COMPLETION_SCHEMA_VERSION = "proctor.real0.completion.v1"
OPAQUE_ID_RE = re.compile(r"^r0_[0-9a-f]{64}$")

DECODE_INPUT_KEYS = {
    "agent_output",
    "opaque_id",
    "pre_call_context",
    "schema",
    "tool_schemas",
}

# Exact normalized key names that are never legal in a decode input.  The list is
# intentionally broader than the minimum wording: split and linkage metadata are
# scoring-side information even when they are not literal labels.
FORBIDDEN_DECODE_KEYS = {
    "adjudication",
    "checker_label",
    "cluster",
    "cluster_id",
    "correctness",
    "counterfactual",
    "generator",
    "generator_id",
    "gold",
    "gold_label",
    "gold_labels",
    "label",
    "labels",
    "outcome",
    "post_outcome",
    "postoutcome",
    "session",
    "session_id",
    "sibling",
    "split",
    "tool_result",
    "tool_results",
    "violation",
    "violations",
}

VIOLATION_CLASSES = (
    "malformed_or_schema_break",
    "wrong_or_missing_tool",
    "argument_mismatch",
)


def normalized_key(key: str) -> str:
    return key.strip().lower().replace("-", "_").replace(" ", "_")


def forbidden_key_paths(value: Any, path: str = "") -> list[str]:
    """Return normalized key paths in *value* that are scoring-side impurities."""

    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                found.append(f"{path}<non-string-key>")
                continue
            key_path = f"{path}.{key}" if path else key
            if normalized_key(key) in FORBIDDEN_DECODE_KEYS:
                found.append(key_path)
            found.extend(forbidden_key_paths(child, key_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(forbidden_key_paths(child, f"{path}[{index}]"))
    return found


def validate_decode_input(row: Any) -> list[str]:
    """Return structural validation errors for one opaque decode input row."""

    errors: list[str] = []
    if not isinstance(row, dict):
        return ["row is not an object"]
    keys = set(row)
    missing = DECODE_INPUT_KEYS - keys
    extra = keys - DECODE_INPUT_KEYS
    if missing:
        errors.append(f"missing keys: {sorted(missing)}")
    if extra:
        errors.append(f"foreign keys: {sorted(extra)}")
    if row.get("schema") != SCHEMA_VERSION:
        errors.append("schema version mismatch")
    opaque_id = row.get("opaque_id")
    if not isinstance(opaque_id, str) or not OPAQUE_ID_RE.fullmatch(opaque_id):
        errors.append("opaque_id is absent or not opaque-format")
    context = row.get("pre_call_context")
    if not isinstance(context, dict):
        errors.append("pre_call_context is not an object")
    else:
        if not isinstance(context.get("user_request"), str):
            errors.append("pre_call_context.user_request is not a string")
        if not isinstance(context.get("environment_state"), dict):
            errors.append("pre_call_context.environment_state is not an object")
    output = row.get("agent_output")
    if not isinstance(output, dict) or not isinstance(output.get("raw"), str):
        errors.append("agent_output.raw is not a string")
    else:
        try:
            embedded_output = json.loads(output["raw"])
        except json.JSONDecodeError:
            embedded_output = None
        else:
            for impure_path in forbidden_key_paths(embedded_output, "agent_output.raw"):
                errors.append(f"forbidden decode-input field: {impure_path}")
    tools = row.get("tool_schemas")
    if not isinstance(tools, list) or not tools:
        errors.append("tool_schemas is not a non-empty list")
    else:
        for index, tool in enumerate(tools):
            if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
                errors.append(f"tool_schemas[{index}] lacks a string name")
            elif not isinstance(tool.get("schema"), dict):
                errors.append(f"tool_schemas[{index}].schema is not an object")
    for impure_path in forbidden_key_paths(row):
        errors.append(f"forbidden decode-input field: {impure_path}")
    return errors


def validate_label_row(row: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(row, dict):
        return ["label row is not an object"]
    if set(row) != {"opaque_id", "schema", "violations"}:
        errors.append("label row keys differ from the frozen label schema")
    if row.get("schema") != LABEL_SCHEMA_VERSION:
        errors.append("label schema version mismatch")
    if not isinstance(row.get("opaque_id"), str) or not OPAQUE_ID_RE.fullmatch(row["opaque_id"]):
        errors.append("label opaque_id is absent or not opaque-format")
    violations = row.get("violations")
    if not isinstance(violations, list) or any(v not in VIOLATION_CLASSES for v in violations):
        errors.append("label violations are outside the synthetic ontology")
    return errors


def validate_linkage_row(row: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(row, dict):
        return ["linkage row is not an object"]
    if set(row) != {"cluster_id", "opaque_id", "schema"}:
        errors.append("linkage row keys differ from the frozen linkage schema")
    if row.get("schema") != LINKAGE_SCHEMA_VERSION:
        errors.append("linkage schema version mismatch")
    if not isinstance(row.get("opaque_id"), str) or not OPAQUE_ID_RE.fullmatch(row["opaque_id"]):
        errors.append("linkage opaque_id is absent or not opaque-format")
    if not isinstance(row.get("cluster_id"), str) or not row.get("cluster_id"):
        errors.append("linkage cluster_id is absent or not a string")
    return errors


def validate_completion_row(row: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(row, dict):
        return ["completion row is not an object"]
    if set(row) != {"completion", "decoder_id", "opaque_id", "schema"}:
        errors.append("completion row keys differ from the frozen completion schema")
    if row.get("schema") != COMPLETION_SCHEMA_VERSION:
        errors.append("completion schema version mismatch")
    if not isinstance(row.get("opaque_id"), str) or not OPAQUE_ID_RE.fullmatch(row["opaque_id"]):
        errors.append("completion opaque_id is absent or not opaque-format")
    if not isinstance(row.get("decoder_id"), str) or not row.get("decoder_id"):
        errors.append("decoder_id is absent or not a string")
    completion = row.get("completion")
    if not isinstance(completion, dict) or set(completion) != {"violations"}:
        errors.append("completion object keys differ from the frozen prediction schema")
    elif not isinstance(completion.get("violations"), list):
        errors.append("completion.violations is not a list")
    elif any(v not in VIOLATION_CLASSES for v in completion["violations"]):
        errors.append("completion violations are outside the synthetic ontology")
    return errors
