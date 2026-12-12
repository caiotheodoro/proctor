"""Protocol 1.4 hosted-artifact accounting, audit reading, and prompt comparison."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from proctor_judge.judge import parse_completion
from proctor_schema import Violation

from proctor_eval import audit14
from proctor_eval.external13 import (
    PROFILES,
    RESAMPLES,
    Row,
    clusters_of,
)
from proctor_eval.external14_admission import load_hosted_reproduction_arm
from proctor_eval.external14_core import weighted_losses
from proctor_eval.external14_spec import (
    HOSTED_ARCHIVE_NAME,
    HOSTED_ARCHIVE_RUN_ID,
    HOSTED_ARCHIVE_TRIGGER_COMMIT,
    HOSTED_ARCHIVE_ZIPS,
    HOSTED_BINDING_CORRECTION_COMMIT,
    MODEL_ARMS,
)
from proctor_eval.stress import cluster_interval
from proctor_eval.stress12 import recipe_means, sign_flip
from proctor_eval.strict_json import strict_json_loads


def hosted_reproduction(
    evidence: Path, name: str, rows: list[Row], raws: list[str]
) -> dict[str, Any] | None:
    """Compare a descriptive hosted artifact with the registered VM completions.

    The hosted folder is `<arm>_hosted`; its internal manifest still names `<arm>`. No
    hypothesis reads this block.
    """
    loaded = load_hosted_reproduction_arm(evidence / "eval" / (name + "_hosted"), name, rows)
    if loaded is None:
        return None
    manifest, again = loaded
    return {
        "identical_completions": sum(
            1 for left, right in zip(raws, again, strict=True) if left == right
        ),
        "manifest": manifest,
        "same_prediction": sum(
            1
            for left, right in zip(raws, again, strict=True)
            if parse_completion(left) == parse_completion(right)
        ),
        "status": "descriptive hosted reproduction; not the registered VM evidence",
        "tasks": len(rows),
    }


def _legacy_hosted_binding_failures(manifest: dict[str, Any]) -> list[str]:
    """Exact strict-provenance bindings absent from the pre-correction hosted artifacts."""
    failures = []
    decoding = manifest.get("decoding", {})
    if not isinstance(decoding, dict):
        failures.append("manifest.decoding is not an object")
        decoding = {}
    effort = manifest.get("effort", {})
    if not isinstance(effort, dict):
        failures.append("manifest.effort is not an object")
        effort = {}
    sessions = manifest.get("sessions", [])
    if not isinstance(sessions, list):
        failures.append("manifest.sessions is not a list")
        sessions = []
    if "evidence_role" not in manifest:
        failures.append(
            "manifest.evidence_role is absent; strict hosted admission requires "
            "descriptive_hosted_reproduction"
        )
    if "threads" not in decoding:
        failures.append(
            "manifest.decoding.threads is absent; strict hosted admission requires the fixed "
            "hosted thread count inside the decode binding"
        )
    if "model_file_sha256" not in manifest:
        failures.append(
            "manifest.model_file_sha256 is absent; strict admission requires the observed "
            "pinned GGUF hash at top level"
        )
    if "effort_reconciliation" not in manifest:
        failures.append(
            "manifest.effort_reconciliation is absent; strict admission requires mechanical "
            "session/row reconciliation"
        )
    if "unlogged_rows" not in effort:
        failures.append(
            "manifest.effort.unlogged_rows is absent; strict admission requires explicit "
            "unlogged-row accounting"
        )
    required_session = (
        "completion_tokens",
        "cpu_seconds",
        "decoding",
        "end_task_index_exclusive",
        "first_task_id",
        "git_head_end",
        "git_head_start",
        "git_tree_dirty_end",
        "git_tree_dirty_start",
        "last_task_id",
        "model_file_sha256",
        "peak_rss_mb",
        "prompt_tokens",
        "start_task_index",
        "wall_seconds",
    )
    if not sessions:
        failures.append(
            "manifest.sessions is empty; strict admission requires closed session records"
        )
    for index, session in enumerate(sessions):
        missing = [key for key in required_session if key not in session]
        if missing:
            failures.append(
                f"manifest.sessions[{index}] lacks strict provenance/resource fields: "
                + ", ".join(missing)
            )
    return failures


def hosted_archive_accounting(evidence: Path) -> dict[str, Any] | None:
    """Surface the legacy hosted artifacts without admitting or scoring them.

    The two artifacts predate the corrective hosted provenance bindings. They are archived
    byte-for-byte under a name that says they are unadmitted. This block accounts for their
    existence and hashes; it never compares their completion content, never scores them, and
    never makes the p14 artifact evidence that the registered VM p14 decode finished.
    """
    root = evidence / HOSTED_ARCHIVE_NAME
    if not root.is_dir():
        return None
    artifacts: dict[str, Any] = {}
    for arm in MODEL_ARMS:
        folder = root / arm / "eval" / arm
        paths = {
            "zip": root / HOSTED_ARCHIVE_ZIPS[arm],
            "decode_request": root / arm / "DECODE_REQUEST.json",
            "completions": folder / "completions.jsonl",
            "manifest": folder / "manifest.json",
            "sessions": folder / "sessions.jsonl",
        }
        if not all(path.is_file() for path in paths.values()):
            artifacts[arm] = {
                "admitted_as_hosted_reproduction": False,
                "admitted_as_registered_evidence": False,
                "scored": False,
                "status": "archive incomplete; unadmitted",
            }
            continue
        raw = {name: path.read_bytes() for name, path in paths.items()}
        try:
            parsed_manifest = strict_json_loads(raw["manifest"].decode())
            manifest = parsed_manifest if isinstance(parsed_manifest, dict) else {}
            completion_rows = len(raw["completions"].decode().splitlines())
        except (UnicodeDecodeError, ValueError):
            manifest = {}
            completion_rows = None
        artifacts[arm] = {
            "admitted_as_hosted_reproduction": False,
            "admitted_as_registered_evidence": False,
            "archive_path": f"evidence/external14/{HOSTED_ARCHIVE_NAME}/{arm}",
            "completion_rows": completion_rows,
            "decode_request_sha256": hashlib.sha256(raw["decode_request"]).hexdigest(),
            "completions_sha256": hashlib.sha256(raw["completions"]).hexdigest(),
            "manifest_sha256": hashlib.sha256(raw["manifest"]).hexdigest(),
            "sessions_sha256": hashlib.sha256(raw["sessions"]).hexdigest(),
            "zip_path": f"evidence/external14/{HOSTED_ARCHIVE_NAME}/{HOSTED_ARCHIVE_ZIPS[arm]}",
            "zip_sha256": hashlib.sha256(raw["zip"]).hexdigest(),
            "scored": False,
            "strict_binding_failures": _legacy_hosted_binding_failures(manifest),
            "used_in_hypothesis_or_prompt_comparison": False,
        }
    return {
        "artifacts": artifacts,
        "binding_correction_commit": HOSTED_BINDING_CORRECTION_COMMIT,
        "status": (
            "legacy hosted artifacts archived but unadmitted: they were produced from a "
            "checkout that predates corrective provenance enforcement, so they are not strict "
            "hosted reproductions, are not registered VM evidence, are not scored, and the "
            "p14 artifact does not complete the registered VM p14 arm"
        ),
        "trigger_commit": HOSTED_ARCHIVE_TRIGGER_COMMIT,
        "workflow_run_id": HOSTED_ARCHIVE_RUN_ID,
        "workflow_url": f"https://github.com/caiotheodoro/proctor/actions/runs/{HOSTED_ARCHIVE_RUN_ID}",
    }


def prompt_comparison(
    rows: list[Row], preds_by_arm: dict[str, list[list[Violation]]], frame: dict[str, Any]
) -> dict[str, Any] | None:
    """Descriptive prompt B minus prompt A. No hypothesis reads it and it is not corrected."""
    first, second = tuple(MODEL_ARMS)
    if first not in preds_by_arm or second not in preds_by_arm:
        return None
    clusters = clusters_of(rows)
    out: dict[str, Any] = {
        "direction": f"{second} minus {first}; negative means the direct prompt has lower loss",
        "level": 0.95,
        "status": "descriptive; not a registered hypothesis and not multiplicity-corrected",
    }
    for profile in PROFILES:
        left = weighted_losses(rows, preds_by_arm[second], profile, frame)
        right = weighted_losses(rows, preds_by_arm[first], profile, frame)
        block = cluster_interval(left, right, clusters, 0.95, resamples=RESAMPLES)
        diffs = [
            a - b
            for a, b in zip(
                recipe_means(left, clusters), recipe_means(right, clusters), strict=True
            )
        ]
        block["sign_flip_p"] = sign_flip(diffs)
        out[profile] = block
    return out


HUMAN_AUDIT_UNAVAILABLE = "registered human audit: unavailable; audit labels are agent-generated"


def read_audit(
    evidence: Path, rows13: list[Row]
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str | None]:
    """Read the historical row-by-row agent audit without classifying it as human input.

    The third return value reports missing historical audit files only. Whether the registered
    human audit is absent, late, or integrated is decided by `build` after checking the separate
    `human_labels.jsonl` seam.
    """
    folder = evidence / audit14.AUDIT_DIR
    cases_path = folder / "cases.jsonl"
    labels_path = folder / "labels.jsonl"
    if not cases_path.is_file() or not labels_path.is_file():
        return None, [], "hand audit: cases.jsonl and labels.jsonl are not both present"
    selected = audit14.audit_rows(rows13)
    cases = audit14.load_cases(cases_path)
    if cases != audit14.cases(selected):
        raise ValueError("audit cases do not regenerate from the deterministic sample rule")
    labels = audit14.load_labels(labels_path, cases, historical_agent_shape=True)
    joined = audit14.join_audit(selected, labels)
    block = audit14.agreement_block(joined)
    block["reader"] = "implementation agent, row by row"
    block["deviation"] = (
        "the frozen protocol registered one human reader; none was available in the "
        "cloud-only round, so the registered human audit stays unmet and these labels "
        "are post hoc descriptive agent labels (docs/DECISIONS.md, 2026-12-05)"
    )
    block["labels_file"] = "evidence/external14/audit/labels.jsonl"
    return block, joined, None


def _read_human_audit(
    evidence: Path, rows: list[Row], agent: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """The late human audit block and joined rows, or None while no human file exists.

    Absence is not failure: the historical agent block remains untouched and the unmet state
    stays explicit. Presence is strict and fails closed: the file must cover the blinded cases
    exactly once, every row must say `reader_kind: "human"`, and exactly one privacy-preserving
    reader role id must cover the file.
    """
    folder = evidence / audit14.AUDIT_DIR
    path = folder / "human_labels.jsonl"
    if not path.is_file():
        return None
    cases = audit14.load_cases(folder / "cases.jsonl")
    selected = audit14.audit_rows(rows)
    if cases != audit14.cases(selected):
        raise ValueError("audit cases do not regenerate from the deterministic sample rule")
    labels = audit14.load_labels(path, cases)
    reader = audit14.require_reader_kind(path, "human")
    joined = audit14.join_audit(selected, labels)
    block = audit14.agreement_block(joined)
    by_case = {row["case_id"]: row["audit_label"] for row in agent}
    pairs = [(by_case[r["case_id"]], r["audit_label"]) for r in joined if r["case_id"] in by_case]
    block["human_vs_agent_kappa"] = audit14._kappa([a for a, _ in pairs], [h for _, h in pairs])
    block["labels_file"] = "evidence/external14/audit/human_labels.jsonl"
    block["post_publication_labels"] = True
    block["available"] = True
    block["reader"] = reader
    block["reader_kind"] = "human"
    block["registered_pre_scoring_timing_met"] = False
    block["status"] = (
        "complete human audit available and integrated descriptively; the frozen "
        "pre-scoring timing boundary remains unmet"
    )
    block["deviation"] = (
        "labels written after protocol 1.4 outcomes were published; see docs/DECISIONS.md"
    )
    return block, joined


def read_human_audit(
    evidence: Path, rows: list[Row], agent: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """The late human audit block, or None while no human file exists."""
    result = _read_human_audit(evidence, rows, agent)
    return None if result is None else result[0]
