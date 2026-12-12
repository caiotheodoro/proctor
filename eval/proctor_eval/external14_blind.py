"""Protocol 1.4 blind export and self-reported prediction scoring."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from proctor_schema import Violation

from proctor_eval import external13 as x
from proctor_eval.evidence import strict_json_file, strict_violation_rows
from proctor_eval.external13 import (
    PROFILES,
    Row,
    arm_block,
    load_frame,
    predictions,
)
from proctor_eval.external14_core import prevalence, sample, weighted_losses
from proctor_eval.external14_spec import (
    BLIND_VERSION,
    EVIDENCE,
    EVIDENCE_13,
)
from proctor_eval.protocol_common import weighted_mean
from proctor_eval.score import ROOT
from proctor_eval.strict_json import strict_json_value_equal


def blinded_rows(rows: list[Row]) -> list[tuple[str, Row]]:
    """Opaque IDs in a deterministic order, with no generator or item id in the export row."""
    ordered = sorted(
        rows,
        key=lambda row: hashlib.sha256(
            (BLIND_VERSION + "|" + row[1]["trace_id"]).encode()
        ).hexdigest(),
    )
    return [(f"blind-{index:03d}", row) for index, row in enumerate(ordered, 1)]


def blind_mapping(rows: list[Row]) -> dict[str, Any]:
    return {
        "format": BLIND_VERSION,
        "tasks": [
            {"registered_task_id": row[1]["trace_id"], "task_id": blind_id}
            for blind_id, row in blinded_rows(rows)
        ],
    }


def write_blind_mapping(path: Path, rows: list[Row]) -> None:
    """Write the scoring mapping outside the repository, so the export stays procedurally blind."""
    resolved = path.resolve()
    if resolved.is_relative_to(ROOT.resolve()):
        raise SystemExit("the blind scoring mapping must be written outside the repository tree")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(blind_mapping(rows), indent=2, sort_keys=True) + "\n")
    resolved.chmod(0o600)


def load_blind_mapping(path: Path, rows: list[Row]) -> dict[str, str]:
    try:
        data = strict_json_file(path, "blind mapping")
    except (OSError, ValueError) as exc:
        raise SystemExit(f"blind mapping is not readable JSON: {exc}") from exc
    expected = blind_mapping(rows)
    if not strict_json_value_equal(data, expected):
        raise SystemExit("blind mapping does not reproduce the registered blind task mapping")
    return {row["task_id"]: row["registered_task_id"] for row in data["tasks"]}


def pair_completeness(rows: list[Row]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for item, _trace in rows:
        counts[item["item_id"]] = counts.get(item["item_id"], 0) + 1
    complete = bool(rows) and all(count == 2 for count in counts.values())
    return {
        "complete_matched_pairs": complete,
        "questions": len(counts),
        "rows": len(rows),
    }


def score_predictions(
    path: Path,
    evidence: Path = EVIDENCE,
    evidence13: Path = EVIDENCE_13,
    blind_map: Path | None = None,
) -> dict[str, Any]:
    """Score an outside arm on any subset of the registered 1.4 tasks.

    Input JSONL rows are `{"task_id", "violations"}`. The output is descriptive and compares
    only the two fixed comparators, both on the submitted rows and under the registered
    prevalence weights. It is not a registered hypothesis test. Prevalence weights are
    meaningful for complete matched pairs; pair-incomplete subsets carry an explicit warning.
    """
    sample_rows = sample(evidence13)
    registered = {trace["trace_id"]: (item, trace) for item, trace in sample_rows}
    given = strict_violation_rows(path, str(path))
    if blind_map is not None:
        mapping = load_blind_mapping(blind_map, sample_rows)
        given = [{**row, "task_id": mapping.get(row["task_id"], row["task_id"])} for row in given]
    ids = [row["task_id"] for row in given]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate task_id")
    unknown = [task_id for task_id in ids if task_id not in registered]
    if unknown:
        raise SystemExit(f"unknown task_id: {unknown[0]}")
    rows = [registered[task_id] for task_id in ids]
    preds = [[Violation.model_validate(v) for v in row["violations"]] for row in given]
    frame = prevalence(load_frame("eval", evidence13))
    out: dict[str, Any] = {}
    arms = {
        "flag_nothing": predictions(rows, x.flag_nothing),
        "schema_only": predictions(rows, x.schema_only),
        "submitted": preds,
    }
    for name, arm_preds in arms.items():
        out[name] = {
            "balanced_sample": arm_block(rows, arm_preds),
            "prevalence_weighted": {
                profile: weighted_mean(weighted_losses(rows, arm_preds, profile, frame))
                for profile in PROFILES
            },
        }
    pairs = pair_completeness(rows)
    warnings = []
    if not pairs["complete_matched_pairs"]:
        warnings.append(
            "the prevalence-weighted block applies frame marginal weights to a subset that "
            "does not consist of complete matched pairs; read it as arithmetic only"
        )
    out["pair_completeness"] = pairs
    out["warnings"] = warnings
    out["status"] = "descriptive; self-reported predictions, no registered hypothesis"
    return out
