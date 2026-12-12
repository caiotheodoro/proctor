"""Deterministic post-hoc unit-integrity audit for the frozen protocol-1.5 frame.

The audit reads only committed frozen frame bytes. It recomputes the intended
exact-duplicate-text cluster partition, reports the cheap disclosure counts, and
explicitly refuses to manufacture corrected outcomes. It writes no inference input,
runs no model, and resamples nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

from proctor_forge.external15 import cluster_ids_by_item, frame_bytes

from proctor_eval.external15_spec import EVIDENCE
from proctor_eval.protocol_common import card_bytes, compare_only, write_bytes
from proctor_eval.strict_json import strict_json_lines, strict_json_loads

AUDIT_NAME = "unit_audit.json"
OUTCOME_RESCORE = "unavailable: corrected-only tasks have no completions; no inference is rerun"


def audit_path(evidence: Path = EVIDENCE) -> Path:
    return evidence / AUDIT_NAME


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return strict_json_lines(path.read_text(), str(path))


def corrected_frame(
    items: list[dict[str, Any]], traces: list[dict[str, Any]], dropped: dict[str, Any]
) -> dict[str, Any]:
    """The frozen frame with only `cluster_id` corrected; every other field is preserved."""
    corrected_ids = cluster_ids_by_item(items)
    return {
        "dropped": dropped,
        "items": [{**item, "cluster_id": corrected_ids[item["item_id"]]} for item in items],
        "traces": [{**trace, "cluster_id": corrected_ids[trace["item_id"]]} for trace in traces],
    }


def build(evidence: Path = EVIDENCE) -> dict[str, Any]:
    folder = evidence / "eval"
    raw = {
        name: (folder / name).read_bytes()
        for name in ("items.jsonl", "traces.jsonl", "dropped.json", "decode_tasks.jsonl")
    }
    items = _read_jsonl(folder / "items.jsonl")
    traces = _read_jsonl(folder / "traces.jsonl")
    dropped = strict_json_loads(raw["dropped.json"].decode())
    corrected = corrected_frame(items, traces, dropped)
    corrected_raw = frame_bytes(corrected)
    corrected_ids = {item["item_id"]: item["cluster_id"] for item in corrected["items"]}
    affected_item_ids = [
        item["item_id"] for item in items if item["cluster_id"] != corrected_ids[item["item_id"]]
    ]
    reassigned_trace_rows = sum(
        trace["cluster_id"] != corrected_ids[trace["item_id"]] for trace in traces
    )
    return {
        "affected_item_ids": affected_item_ids,
        "corrected": {
            "cluster_count": len(set(corrected_ids.values())),
            "items_sha256": _sha256(corrected_raw["items.jsonl"]),
            "traces_sha256": _sha256(corrected_raw["traces.jsonl"]),
        },
        "evidence_status": "post_hoc_unit_integrity_audit_not_outcome_evidence",
        "frozen": {
            "cluster_count": len({item["cluster_id"] for item in items}),
            "items_sha256": _sha256(raw["items.jsonl"]),
            "traces_sha256": _sha256(raw["traces.jsonl"]),
        },
        "input_sha256": {
            "decode_tasks": _sha256(raw["decode_tasks.jsonl"]),
            "dropped": _sha256(raw["dropped.json"]),
            "items": _sha256(raw["items.jsonl"]),
            "traces": _sha256(raw["traces.jsonl"]),
        },
        "outcome_rescore": OUTCOME_RESCORE,
        "reassigned_trace_row_count": reassigned_trace_rows,
        "unit_defect": (
            "the frozen builder chose the sorted-first scenario key as the union target "
            "but iterated the arrival-order key list; when the first arrival-order key "
            "was not the sorted-first key, that scenario group was never unioned"
        ),
    }


def write(evidence: Path = EVIDENCE) -> Path:
    path = audit_path(evidence)
    write_bytes(path, card_bytes(build(evidence)))
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.external15_unit_audit")
    parser.add_argument("command", choices=("check", "write"))
    args = parser.parse_args(argv)
    if args.command == "write":
        print(write())
        return
    failure = compare_only(audit_path(), card_bytes(build()))
    if failure is not None:
        print(failure, file=sys.stderr)
        raise SystemExit(1)
    print("evidence/external15/unit_audit.json regenerates byte for byte")


if __name__ == "__main__":
    main()
