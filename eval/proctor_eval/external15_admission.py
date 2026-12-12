"""Protocol 1.5 model evidence admission, checkpoint accounting, and scoring blocks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from proctor_schema import Violation

from proctor_eval.evidence import parse_registered_completion
from proctor_eval.external13 import Row, arm_block
from proctor_eval.external15_core import (
    aligned_subset,
    clusters_of,
    comparison_test,
    h16_primary_rows,
    pair_control,
    ratio_key,
    weighted_losses,
)
from proctor_eval.external15_spec import (
    COMPARATORS,
    MODEL_ARMS,
    PROMPTS,
    RATIOS,
    ROUND26_EVIDENCE_STATUS,
)
from proctor_eval.external15_support import session_time_endpoints
from proctor_eval.protocol_common import (
    weighted_mean,
)
from proctor_eval.provenance import reconcile_sessions, reconciliation_is_explicit
from proctor_eval.strict_json import strict_json_lines


def checkpoint_block(folder: Path, rows: list[Row], arm: str) -> dict[str, Any] | None:
    completions = folder / "completions.jsonl"
    manifest = folder / "manifest.json"
    if manifest.is_file() or not completions.is_file():
        return None
    try:
        raw = completions.read_bytes()
        lines = strict_json_lines(raw.decode(), "completions.jsonl")
    except (ValueError, UnicodeDecodeError):
        return {"status": "invalid checkpoint: malformed JSONL; not a result and not scored"}
    ids = [line.get("task_id") if isinstance(line, dict) else None for line in lines]
    want = [trace["trace_id"] for _, trace in rows]
    sessions_path = folder / "sessions.jsonl"
    sessions = []
    if sessions_path.is_file():
        try:
            sessions = strict_json_lines(sessions_path.read_text(), "sessions.jsonl")
        except (ValueError, UnicodeDecodeError):
            return {
                "completions_sha256": hashlib.sha256(raw).hexdigest(),
                "status": (
                    "invalid checkpoint: malformed sessions.jsonl; not a result and not scored"
                ),
            }
    reconciliation = reconcile_sessions(ids, sessions, arm)
    fail_closed = bool(reconciliation["unlogged_rows"]) or not reconciliation_is_explicit(
        reconciliation
    )
    return {
        "completions_sha256": hashlib.sha256(raw).hexdigest(),
        "crash_recovery": (
            "fail-closed: rows outside closed sessions make the checkpoint permanently unadmissible"
            if fail_closed
            else "closed-session exact prefix; rerun may resume"
        ),
        "effort_reconciliation": reconciliation,
        "exact_prefix": ids == want[: len(ids)],
        "registered_rows": len(rows),
        "rows": len(lines),
        "sessions": len(sessions),
        "status": "checkpoint only; not a result and not scored",
        "unadmissible_unlogged_rows": fail_closed,
        "unique_task_ids": len(set(ids)) == len(ids),
    }


def round26_effort_scope(manifest: dict[str, Any]) -> dict[str, Any]:
    """Artifact-derived effort-scope bounds for the demoted round-26 outputs.

    The whole-second session timestamps begin before model construction; the effort
    clocks begin after construction. Their difference is an approximate unmeasured
    construction-scope bound, not corrected effort.
    """
    sessions = manifest.get("sessions", [])
    endpoints = session_time_endpoints(sessions)
    effort = manifest.get("effort", {})
    span = (endpoints[1] - endpoints[0]).total_seconds() if endpoints else None
    wall = effort.get("wall_seconds")
    outside = round(span - float(wall), 1) if span is not None and wall is not None else None
    decoding = manifest.get("decoding", {})
    host = sessions[0].get("host", {}) if sessions and isinstance(sessions[0], dict) else {}
    return {
        "actual_thread_configuration": {
            "batch_prompt_processing_threads": host.get("logical_cpus"),
            "batch_prompt_processing_basis": (
                "omitted n_threads_batch in llama-cpp-python 0.3.38 defaults to the host CPU count"
            ),
            "generation_threads": decoding.get("threads"),
        },
        "cpu_effort_distortion": (
            "reported CPU seconds include the unintended batch/prompt-processing threads"
        ),
        "generation_loop_cpu_seconds": effort.get("cpu_seconds"),
        "generation_loop_wall_seconds": wall,
        "model_load_cpu_seconds": None,
        "model_load_wall_seconds": None,
        "timestamp_span_seconds_outside_measured_clock": outside,
        "timestamp_span_basis": (
            "self-written whole-second session timestamp span minus the rounded generation-loop "
            "wall clock; an approximate bound, not corrected effort"
        ),
        "uncorrectable": (
            "model-load effort and batch-thread distortion cannot be reconstructed; no corrected "
            "effort is estimated"
        ),
    }


def parse_completion_15(name: str, text: str) -> tuple[list[Violation], bool]:
    """Parse one protocol-1.5 completion under the exact schema of its prompt arm."""
    return parse_registered_completion(text, PROMPTS[MODEL_ARMS[name]]["schema"])


def model_block(
    name: str,
    manifest: dict,
    raws: list[str],
    rows: list[Row],
    comparator_preds: dict[str, list[list[Violation]]],
    frame: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[list[Violation]]]:
    parsed = [parse_completion_15(name, raw) for raw in raws]
    preds = [pred for pred, _ in parsed]
    clusters = clusters_of(rows)
    weighted = {}
    for ratio in RATIOS:
        weighted[ratio_key(ratio)] = weighted_mean(weighted_losses(rows, preds, ratio, frame))
    card_manifest = json.loads(json.dumps(manifest))
    had_self_written_role = card_manifest.pop("evidence_role", None) is not None
    card_manifest["self_written_evidence_role"] = {
        "status": "superseded_by_round26_demotion",
        "value": (
            "omitted from the card so the false original self-label is not restated; "
            "the exact preserved bytes remain hash-pinned in the evidence folder"
        ),
        "was_present": had_self_written_role,
    }
    block: dict[str, Any] = {
        "block_on_balanced_sample": arm_block(rows, preds),
        "distinct_completions": len(set(raws)),
        "manifest": card_manifest,
        "n": len(rows),
        "parse_misses": sum(1 for _, missed in parsed if missed),
        "parsed_nonempty": sum(1 for pred in preds if pred),
        "prevalence_weighted": weighted,
        "prompt_id": MODEL_ARMS[name],
        "evidence_status": ROUND26_EVIDENCE_STATUS,
        "registered_protocol_1_5_evidence": False,
        "artifact_self_label_superseded": True,
        "effort_scope": round26_effort_scope(manifest),
    }
    tests: dict[str, Any] = {}
    for ratio in RATIOS:
        key = ratio_key(ratio)
        model = weighted_losses(rows, preds, ratio, frame)
        for comparator in COMPARATORS:
            other = weighted_losses(rows, comparator_preds[comparator], ratio, frame)
            tests[f"h15_{name}_{key}_{comparator}"] = comparison_test(
                model, other, clusters, comparator
            )
    h16_rows = h16_primary_rows(rows)
    tests[f"h16_{name}"] = pair_control(h16_rows, aligned_subset(rows, preds, h16_rows))
    for key, test in tests.items():
        if "verdict" in test:
            test["descriptive_verdict"] = test.pop("verdict")
        if key.startswith("h16_") and "supported" in test:
            test["descriptive_supported"] = test.pop("supported")
        test["evidence_status"] = ROUND26_EVIDENCE_STATUS
        test["registered_protocol_1_5_evidence"] = False
    return block, tests, preds
