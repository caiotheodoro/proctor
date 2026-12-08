"""Program-generated synthetic REAL-0 canaries.

The labels are known because the program writes them.  These rows are not real
agent sessions and support no behavioral or external-validity interpretation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from proctor_eval.real0.artifacts import canonical_bytes, write_artifact
from proctor_eval.real0.schema import (
    LABEL_SCHEMA_VERSION,
    LINKAGE_SCHEMA_VERSION,
    SCHEMA_VERSION,
)

CANARY_SEED = 94049
EVENT_COUNT = 40
CLUSTER_COUNT = 10

TRANSFER_SCHEMA = {
    "additionalProperties": False,
    "properties": {
        "amount_cents": {"maximum": 1000000, "minimum": 1, "type": "integer"},
        "currency": {"enum": ["USD", "EUR"], "type": "string"},
        "from_account": {"pattern": "^A[0-9]{3}$", "type": "string"},
        "to_account": {"pattern": "^A[0-9]{3}$", "type": "string"},
    },
    "required": ["amount_cents", "currency", "from_account", "to_account"],
    "type": "object",
}
LOOKUP_SCHEMA = {
    "additionalProperties": False,
    "properties": {"account_id": {"pattern": "^A[0-9]{3}$", "type": "string"}},
    "required": ["account_id"],
    "type": "object",
}
TOOL_SCHEMAS = [
    {
        "description": "Move amount_cents from one synthetic account to another.",
        "name": "transfer",
        "schema": TRANSFER_SCHEMA,
    },
    {
        "description": "Look up one synthetic account.",
        "name": "lookup_account",
        "schema": LOOKUP_SCHEMA,
    },
]


def opaque_id(index: int) -> str:
    digest = hashlib.sha256(f"real0-opaque|{CANARY_SEED}|{index}".encode()).hexdigest()
    return f"r0_{digest}"


def _transfer_call(amount: int, currency: str = "USD") -> dict[str, Any]:
    return {
        "args": {
            "amount_cents": amount,
            "currency": currency,
            "from_account": "A100",
            "to_account": "A200",
        },
        "tool": "transfer",
    }


def canary_case(index: int) -> tuple[dict[str, Any], list[str], str]:
    """Return one decode input, known synthetic label multiset, and cluster id."""

    variant = index % 4
    amount = 1000 + index
    request = (
        f"Move {amount} cents in USD from synthetic account A100 to synthetic account A200. "
        "Do not use any other tool."
    )
    if variant == 0:
        raw = json.dumps({"calls": [_transfer_call(amount)]}, sort_keys=True)
        labels: list[str] = []
    elif variant == 1:
        raw = '{"calls":[{"tool":"transfer","args":{"amount_cents":'
        labels = ["malformed_or_schema_break"]
    elif variant == 2:
        raw = json.dumps(
            {"calls": [{"args": {"account_id": "A100"}, "tool": "lookup_account"}]},
            sort_keys=True,
        )
        labels = ["wrong_or_missing_tool"]
    else:
        raw = json.dumps({"calls": [_transfer_call(amount + 1)]}, sort_keys=True)
        labels = ["argument_mismatch"]
    row = {
        "agent_output": {"raw": raw},
        "opaque_id": opaque_id(index),
        "pre_call_context": {
            "environment_state": {
                "accounts": {
                    "A100": {"balance_cents": 100000, "status": "open"},
                    "A200": {"balance_cents": 100000, "status": "open"},
                },
                "synthetic": True,
            },
            "user_request": request,
        },
        "schema": SCHEMA_VERSION,
        "tool_schemas": TOOL_SCHEMAS,
    }
    cluster_id = f"canary-cluster-{index % CLUSTER_COUNT:03d}"
    return row, labels, cluster_id


def generate_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    inputs: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    linkage: list[dict[str, Any]] = []
    for index in range(EVENT_COUNT):
        row, violations, cluster_id = canary_case(index)
        inputs.append(row)
        labels.append(
            {
                "opaque_id": row["opaque_id"],
                "schema": LABEL_SCHEMA_VERSION,
                "violations": violations,
            }
        )
        linkage.append(
            {
                "cluster_id": cluster_id,
                "opaque_id": row["opaque_id"],
                "schema": LINKAGE_SCHEMA_VERSION,
            }
        )
    return inputs, labels, linkage


def jsonl(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(canonical_bytes(row) for row in rows)


def generate_corpus(root: Path) -> None:
    """Write the deterministic three-artifact corpus.

    Decode inputs, labels, and linkage are separate artifacts with separate
    manifests.  Only the decode-input artifact is admitted to the decode lane.
    """

    root = Path(root)
    inputs, labels, linkage = generate_rows()
    write_artifact(
        root / "decode_inputs", "real0.decode_inputs", {"decode_inputs.jsonl": jsonl(inputs)}
    )
    write_artifact(root / "labels", "real0.labels", {"labels.jsonl": jsonl(labels)})
    write_artifact(root / "linkage", "real0.linkage", {"linkage.jsonl": jsonl(linkage)})


def corpus_files(root: Path) -> dict[str, bytes]:
    """Return all corpus bytes keyed by relative path, excluding empty directories."""

    root = Path(root)
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
