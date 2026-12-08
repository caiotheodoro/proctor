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

# Canonicalized key spellings that are never legal in a decode input.  This is a
# lexical admission screen over close spellings, not proof that no meaning-bearing
# scoring information exists.  The exact envelopes below provide the structural
# bound: foreign keys are rejected even when their names are outside this list.
FORBIDDEN_DECODE_KEYS = {
    "adjudication",
    "adjudicator",
    "answer",
    "answers",
    "checker_label",
    "class",
    "classes",
    "cluster",
    "cluster_id",
    "correct",
    "correct_answer",
    "correct_answers",
    "correctness",
    "counterfactual",
    "evaluation",
    "evaluator",
    "expected",
    "expected_answer",
    "expected_answers",
    "expected_label",
    "expected_labels",
    "generator",
    "generator_id",
    "gold",
    "gold_label",
    "gold_labels",
    "grader",
    "grading",
    "ground_truth",
    "human_label",
    "human_labels",
    "label",
    "labels",
    "outcome",
    "post_outcome",
    "postoutcome",
    "score",
    "scores",
    "session",
    "session_id",
    "sibling",
    "split",
    "target",
    "targets",
    "tool_result",
    "tool_results",
    "truth",
    "violation",
    "violation_id",
    "violation_ids",
    "violation_type",
    "violation_types",
    "violations",
}

CONTEXT_KEYS = {"environment_state", "user_request"}
ENVIRONMENT_KEYS = {"accounts", "synthetic"}
ACCOUNT_KEYS = {"A100", "A200"}
ACCOUNT_STATE_KEYS = {"balance_cents", "status"}
AGENT_OUTPUT_KEYS = {"raw"}
TOOL_SCHEMA_KEYS = {"description", "name", "schema"}
FORBIDDEN_DECODE_COMPACT_KEYS = {key.replace("_", "") for key in FORBIDDEN_DECODE_KEYS}

VIOLATION_CLASSES = (
    "malformed_or_schema_break",
    "wrong_or_missing_tool",
    "argument_mismatch",
)


def normalized_key(key: str) -> str:
    """Canonicalize camel-case and mixed-separator key spellings for the lexical screen."""

    spaced = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", key.strip())
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", spaced)
    spaced = re.sub(r"[^0-9A-Za-z]+", "_", spaced)
    return re.sub(r"_+", "_", spaced).strip("_").casefold()


def forbidden_key_paths(value: Any, path: str = "") -> list[str]:
    """Return canonicalized key paths caught by the bounded lexical admission screen.

    Strings that contain complete JSON objects or arrays are decoded recursively.
    The result is only evidence about these spellings and parseable containers; it
    is not evidence that no meaning-bearing scoring information remains.
    """

    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                found.append(f"{path}<non-string-key>")
                continue
            key_path = f"{path}.{key}" if path else key
            canonical = normalized_key(key)
            if (
                canonical in FORBIDDEN_DECODE_KEYS
                or canonical.replace("_", "") in FORBIDDEN_DECODE_COMPACT_KEYS
            ):
                found.append(key_path)
            found.extend(forbidden_key_paths(child, key_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(forbidden_key_paths(child, f"{path}[{index}]"))
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("{", "[")):
            try:
                embedded = json.loads(stripped)
            except json.JSONDecodeError:
                embedded = None
            if isinstance(embedded, (dict, list)):
                found.extend(forbidden_key_paths(embedded, f"{path}<json>"))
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
        if set(context) != CONTEXT_KEYS:
            errors.append("pre_call_context envelope keys differ from the frozen schema")
        if not isinstance(context.get("user_request"), str):
            errors.append("pre_call_context.user_request is not a string")
        environment = context.get("environment_state")
        if not isinstance(environment, dict):
            errors.append("pre_call_context.environment_state is not an object")
        else:
            if set(environment) != ENVIRONMENT_KEYS:
                errors.append("environment_state envelope keys differ from the frozen schema")
            if not isinstance(environment.get("synthetic"), bool):
                errors.append("environment_state.synthetic is not boolean")
            accounts = environment.get("accounts")
            if not isinstance(accounts, dict):
                errors.append("environment_state.accounts is not an object")
            else:
                if set(accounts) != ACCOUNT_KEYS:
                    errors.append("environment_state.accounts keys differ from the frozen schema")
                for account_id in sorted(ACCOUNT_KEYS & set(accounts)):
                    account = accounts[account_id]
                    if not isinstance(account, dict) or set(account) != ACCOUNT_STATE_KEYS:
                        errors.append(
                            f"account {account_id} envelope differs from the frozen schema"
                        )
                    elif not isinstance(account.get("balance_cents"), int) or not isinstance(
                        account.get("status"), str
                    ):
                        errors.append(
                            f"account {account_id} field types differ from the frozen schema"
                        )
    output = row.get("agent_output")
    if not isinstance(output, dict):
        errors.append("agent_output is not an object")
    else:
        if set(output) != AGENT_OUTPUT_KEYS:
            errors.append("agent_output envelope keys differ from the frozen schema")
        if not isinstance(output.get("raw"), str):
            errors.append("agent_output.raw is not a string")
    tools = row.get("tool_schemas")
    if not isinstance(tools, list) or not tools:
        errors.append("tool_schemas is not a non-empty list")
    else:
        for index, tool in enumerate(tools):
            if not isinstance(tool, dict):
                errors.append(f"tool_schemas[{index}] is not an object")
            elif set(tool) != TOOL_SCHEMA_KEYS:
                errors.append(f"tool_schemas[{index}] envelope keys differ from the frozen schema")
            elif not isinstance(tool.get("description"), str) or not isinstance(
                tool.get("name"), str
            ):
                errors.append(f"tool_schemas[{index}] lacks string description/name")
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
