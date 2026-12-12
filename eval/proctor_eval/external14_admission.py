"""Protocol 1.4 model evidence admission and checkpoint accounting."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from proctor_schema import Violation

from proctor_eval import external13 as x
from proctor_eval.evidence import (
    EvidenceShapeError,
    parse_registered_completion,
    strict_completion_rows,
    strict_json_file,
    strict_jsonl_file,
)
from proctor_eval.evidence_manifests import (
    EXTERNAL14_MANIFEST_SCHEMA,
    exact_schema_errors,
    validate_external14_sessions,
)
from proctor_eval.external13 import (
    ALPHA,
    PROFILES,
    Row,
    arm_block,
    clusters_of,
    pair_control,
    task_list_sha256,
)
from proctor_eval.external14_core import comparison_test, weighted_losses
from proctor_eval.external14_spec import (
    COMPARATORS,
    HOSTED_EVIDENCE_ROLE,
    HOSTED_REPRODUCTION_THREADS,
    MODEL_ARMS,
    MODEL_FILE,
    PROMPTS,
    REGISTERED_DECODING,
    REGISTERED_EVIDENCE_ROLE,
    TESTS,
)
from proctor_eval.protocol_common import (
    schema_sha,
    system_sha,
    weighted_mean,
)
from proctor_eval.provenance import (
    _decoding_bound,
    _effort_bound,
    _session_provenance_bound,
    reconcile_sessions,
    reconciliation_is_explicit,
)
from proctor_eval.score import task_loss
from proctor_eval.strict_json import StrictJSONError


def _load_bound_arm(
    folder: Path, name: str, rows: list[Row], role: str, threads: int
) -> tuple[dict, list[str]] | None:
    """Manifest and raw completions, or None unless every registered binding holds."""
    manifest_path = folder / "manifest.json"
    completions = folder / "completions.jsonl"
    if not manifest_path.is_file() or not completions.is_file():
        return None
    try:
        manifest = strict_json_file(manifest_path, str(manifest_path))
        raw = completions.read_bytes()
        lines = strict_completion_rows(completions, str(completions))
    except (StrictJSONError, EvidenceShapeError):
        raise
    except (ValueError, UnicodeDecodeError):
        return None
    if exact_schema_errors(manifest, EXTERNAL14_MANIFEST_SCHEMA, "protocol-1.4 manifest"):
        return None
    if validate_external14_sessions(folder, manifest, "protocol-1.4 evidence"):
        return None
    prompt_id = MODEL_ARMS[name]
    prompt = PROMPTS[prompt_id]
    ids = [line.get("task_id") for line in lines]
    sessions = manifest.get("sessions")
    recon = manifest.get("effort_reconciliation")
    allow_legacy = role == REGISTERED_EVIDENCE_ROLE
    recon_ok = False
    if isinstance(sessions, list) and isinstance(recon, dict):
        expected = reconcile_sessions(ids, sessions, name, allow_legacy=allow_legacy)
        recon_ok = (
            bool(sessions)
            and reconciliation_is_explicit(expected)
            and recon == expected
            and expected["unlogged_rows"] < expected["completion_rows"]
        )
    checks = (
        manifest.get("arm") == name,
        manifest.get("completions_sha256") == hashlib.sha256(raw).hexdigest(),
        manifest.get("model") == MODEL_FILE,
        manifest.get("model_file_sha256") == MODEL_FILE["file_sha256"],
        manifest.get("evidence_role") == role,
        manifest.get("prompt", {}).get("id") == prompt_id,
        manifest.get("prompt", {}).get("version") == prompt["version"],
        manifest.get("prompt", {}).get("system_sha256") == system_sha(prompt["system"]),
        manifest.get("decoding", {}).get("response_schema_sha256") == schema_sha(prompt["schema"]),
        _decoding_bound(manifest.get("decoding", {}), threads),
        isinstance(sessions, list)
        and _session_provenance_bound(sessions, name, threads, ids, allow_legacy=allow_legacy),
        _effort_bound(
            manifest.get("effort", {}), sessions, recon if isinstance(recon, dict) else {}
        ),
        manifest.get("task_list_sha256") == task_list_sha256(rows),
        ids == [t["trace_id"] for _, t in rows],
        recon_ok,
    )
    if not all(checks):
        return None
    return manifest, [line["completion"] for line in lines]


def load_arm(folder: Path, name: str, rows: list[Row]) -> tuple[dict, list[str]] | None:
    """Registered VM evidence only: the frozen decode parameters, including 3 threads."""
    return _load_bound_arm(
        folder, name, rows, REGISTERED_EVIDENCE_ROLE, REGISTERED_DECODING["threads"]
    )


def load_hosted_reproduction_arm(
    folder: Path, name: str, rows: list[Row]
) -> tuple[dict, list[str]] | None:
    """Descriptive hosted evidence only, separately labelled and never registered evidence."""
    return _load_bound_arm(folder, name, rows, HOSTED_EVIDENCE_ROLE, HOSTED_REPRODUCTION_THREADS)


def _pair_control_14(rows: list[Row], preds: list[list[Violation]]) -> dict[str, Any]:
    got = pair_control(rows, preds)
    got["supported"] = (
        got["failed_only_flagged"] > got["passed_only_flagged"] and got["p"] < ALPHA / TESTS
    )
    return got


def _gold_from_audit_label(label: str) -> list[Violation]:
    return [] if label == "clean" else [x._v(label)]


def audit_subset_block(
    rows: list[Row], joined: list[dict[str, Any]], preds_by_arm: dict[str, list[list[Violation]]]
) -> dict[str, Any]:
    """Descriptive re-score on clear audited rows, using the caller-supplied audit label as gold.

    The registered contract is human-gold. `build` therefore switches this input to the
    strictly validated human rows whenever `human_labels.jsonl` exists. The historical
    no-human-file fallback remains the already-published agent-label descriptive block; it is
    not represented as human input.
    """
    by_id = {row["trace_id"]: row for row in joined if row["audit_label"] != "unclear"}
    positions = [index for index, (_, trace) in enumerate(rows) if trace["trace_id"] in by_id]
    subset = [rows[index] for index in positions]
    out: dict[str, Any] = {
        "clear_rows": len(subset),
        "status": "descriptive; no hypothesis reads it and unclear rows are excluded",
    }
    for name, all_preds in sorted(preds_by_arm.items()):
        preds = [all_preds[index] for index in positions]
        block: dict[str, Any] = {}
        for profile in PROFILES:
            values = [
                task_loss(
                    _gold_from_audit_label(by_id[trace["trace_id"]]["audit_label"]), pred, profile
                )
                for (_, trace), pred in zip(subset, preds, strict=True)
            ]
            block[profile] = {
                "mean": round(sum(values) / len(values), 6) if values else None,
                "total": sum(values),
            }
        exact = sum(
            {v.klass for v in pred}
            == {v.klass for v in _gold_from_audit_label(by_id[trace["trace_id"]]["audit_label"])}
            for (_, trace), pred in zip(subset, preds, strict=True)
        )
        block["exact_label_rows"] = exact
        out[name] = block
    return out


def parse_completion_14(name: str, text: str) -> tuple[list[Violation], bool]:
    """Parse one protocol-1.4 completion under the exact schema of its prompt arm."""
    return parse_registered_completion(text, PROMPTS[MODEL_ARMS[name]]["schema"])


def model_block(
    name: str,
    manifest: dict,
    raws: list[str],
    rows: list[Row],
    comparator_preds: dict[str, list[list[Violation]]],
    frame: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[list[Violation]]]:
    parsed = [parse_completion_14(name, raw) for raw in raws]
    preds = [pred for pred, _ in parsed]
    clusters = clusters_of(rows)
    weighted = {}
    for profile in PROFILES:
        weighted[profile] = weighted_mean(weighted_losses(rows, preds, profile, frame))
    block: dict[str, Any] = {
        "block_on_balanced_sample": arm_block(rows, preds),
        "distinct_completions": len(set(raws)),
        "effort_scope": (
            "closed-session effort only; excludes rows outside closed sessions and any "
            "unlogged duplicate/abortive writer work; not total inference effort"
        ),
        "manifest": manifest,
        "n": len(rows),
        "parse_misses": sum(1 for _, missed in parsed if missed),
        "parsed_nonempty": sum(1 for pred in preds if pred),
        "prevalence_weighted": weighted,
        "prompt_id": MODEL_ARMS[name],
    }
    tests: dict[str, Any] = {}
    for profile in PROFILES:
        model = weighted_losses(rows, preds, profile, frame)
        for comparator in COMPARATORS:
            other = weighted_losses(rows, comparator_preds[comparator], profile, frame)
            tests[f"h13_{name}_{profile}_{comparator}"] = comparison_test(
                model, other, clusters, comparator
            )
    tests[f"h14_{name}"] = _pair_control_14(rows, preds)
    return block, tests, preds


def checkpoint_block(folder: Path, rows: list[Row], arm: str) -> dict[str, Any] | None:
    """A partial exact-prefix checkpoint, surfaced so it cannot be mistaken for a result."""
    completions = folder / "completions.jsonl"
    manifest = folder / "manifest.json"
    if manifest.is_file() or not completions.is_file():
        return None
    try:
        raw = completions.read_bytes()
        lines = strict_completion_rows(completions, str(completions))
    except (ValueError, UnicodeDecodeError):
        return {"status": "invalid checkpoint: malformed JSONL; not a result and not scored"}
    ids = [line.get("task_id") for line in lines]
    want = [trace["trace_id"] for _, trace in rows]
    sessions_path = folder / "sessions.jsonl"
    sessions = []
    if sessions_path.is_file():
        sessions = strict_jsonl_file(sessions_path, "sessions.jsonl")
    reconciliation = reconcile_sessions(ids, sessions, arm)
    exact = ids == want[: len(ids)]
    return {
        "all_completion_strings": all(isinstance(line.get("completion"), str) for line in lines),
        "completions_sha256": hashlib.sha256(raw).hexdigest(),
        "cpu_seconds_logged": round(sum(float(item.get("cpu_seconds", 0)) for item in sessions), 1),
        "effort_reconciliation": reconciliation,
        "exact_prefix": exact,
        "peak_rss_mb_logged": max(
            (float(item.get("peak_rss_mb", 0)) for item in sessions), default=None
        ),
        "prompt_tokens_logged": sum(int(item.get("prompt_tokens", 0)) for item in sessions),
        "completion_tokens_logged": sum(int(item.get("completion_tokens", 0)) for item in sessions),
        "registered_rows": len(rows),
        "rows": len(lines),
        "rows_not_in_closed_sessions": reconciliation["unlogged_rows"],
        "sessions": len(sessions),
        "status": "checkpoint only; not a result and not scored",
        "unique_task_ids": len(set(ids)) == len(ids),
    }
