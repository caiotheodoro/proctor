"""Protocol 1.4: one stronger reader, two prompts, fixed cheap comparators.

`docs/PRE-REGISTRATION-1.4.md`. Post hoc with respect to every earlier protocol. The tasks
are exactly the protocol 1.3 matched evaluation sample, so the frame, split, labels and unit
do not move. What changes is registered in advance here: one 14B local reader, a second
prompt, fixed `schema_only` and `flag_nothing` comparators, and a prevalence-weighted
estimand. No model is called in this module; raw completions are rescored from disk.

Unit of randomness: the question (`item_id`). Intervals resample whole matched pairs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

from proctor_judge.judge import parse_completion
from proctor_judge.prompt13 import (
    PROMPT_VERSION as PROMPT_VERSION_13,
)
from proctor_judge.prompt13 import (
    RESPONSE_SCHEMA_13,
    SYSTEM_13,
    messages_13,
)
from proctor_judge.prompt14 import (
    PROMPT_VERSION_14,
    RESPONSE_SCHEMA_14_DIRECT,
    SYSTEM_14_DIRECT,
    messages_14,
)
from proctor_schema import Violation

from proctor_eval import audit14
from proctor_eval import external13 as x
from proctor_eval.external13 import (
    ALPHA,
    EVAL_ITEMS,
    EVAL_SAMPLE_SEED,
    PROFILES,
    RESAMPLES,
    Row,
    arm_block,
    clusters_of,
    frame_block,
    label_counts,
    load_frame,
    matched_sample,
    pair_control,
    predictions,
    task_list_sha256,
)
from proctor_eval.robust import second_readings
from proctor_eval.score import ROOT, task_loss
from proctor_eval.stress import cluster_interval
from proctor_eval.stress12 import POWER, detectable, recipe_means, sign_flip

PROTOCOL = "1.4.0"
EVIDENCE = ROOT / "evidence" / "external14"
EVIDENCE_13 = ROOT / "evidence" / "external13"
CARD = ROOT / "EXTERNAL14_CARD.json"
MODEL_FILE = {
    "file": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
    "file_sha256": "e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008",
    "repo": "bartowski/Qwen2.5-14B-Instruct-GGUF",
    "revision": "05244aa5d871c661c80082a15d3bce44714d068d",
}
PROMPTS: dict[str, dict[str, Any]] = {
    "p13_rationale": {
        "messages": messages_13,
        "schema": RESPONSE_SCHEMA_13,
        "system": SYSTEM_13,
        "version": PROMPT_VERSION_13,
    },
    "p14_direct": {
        "messages": messages_14,
        "schema": RESPONSE_SCHEMA_14_DIRECT,
        "system": SYSTEM_14_DIRECT,
        "version": PROMPT_VERSION_14,
    },
}
MODEL_ARMS = {
    "ext14_qwen14b_q4_p13": "p13_rationale",
    "ext14_qwen14b_q4_p14": "p14_direct",
}
COMPARATORS = ("schema_only", "flag_nothing")
# Eight H13 comparisons (two prompts x two profiles x two fixed comparators) plus two H14
# pair controls, one per prompt.
TESTS = 8 + len(MODEL_ARMS)
LEVEL = 1 - ALPHA / TESTS
EXPECTED_TASK_LIST_SHA256 = "4e7108dc19219e8eb76247ebdef5d91fdc8fbbd8c5c91cb46e716302dc05fba5"

REGISTERED_DECODING = {
    "max_tokens": 200,
    "n_ctx": 4096,
    "sampler_seed": 0,
    "temperature": 0.0,
    "threads": 3,
}
HOSTED_REPRODUCTION_THREADS = 4
REGISTERED_EVIDENCE_ROLE = "registered_vm"
HOSTED_EVIDENCE_ROLE = "descriptive_hosted_reproduction"
HOSTED_ARCHIVE_NAME = "hosted_run_47540116665_unadmitted"
HOSTED_ARCHIVE_RUN_ID = 47540116665
HOSTED_ARCHIVE_TRIGGER_COMMIT = "f5130bc5d9902ec9dae2cc4c18369efccc20aeab"
HOSTED_BINDING_CORRECTION_COMMIT = "2eb5727522367579bd62cf907eab37523e7d0e80"
HOSTED_ARCHIVE_ZIPS = {
    "ext14_qwen14b_q4_p13": "p13-hosted.zip",
    "ext14_qwen14b_q4_p14": "p14-hosted.zip",
}
BLIND_VERSION = "external14-blind-v1"
# Corrective provenance for the checkpointed p13 decode, recorded post hoc on 2026-12-05.
# The first closed legacy session started at row 1. Rows 37-40 were written by a session that
# never closed; the resumed legacy process started at row 41. Indices here are zero-based.
LEGACY_SESSION_STARTS = {"ext14_qwen14b_q4_p13": {0: 0, 1: 40}}


def schema_sha(schema: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


def system_sha(system: str) -> str:
    return hashlib.sha256(system.encode()).hexdigest()


def sample(evidence: Path = EVIDENCE_13) -> list[Row]:
    rows = load_frame("eval", evidence)
    got = matched_sample(rows, EVAL_SAMPLE_SEED, EVAL_ITEMS)
    if task_list_sha256(got) != EXPECTED_TASK_LIST_SHA256:
        raise ValueError("the protocol 1.4 task list is not the protocol 1.3 evaluation sample")
    return got


def prevalence(rows: list[Row]) -> dict[str, Any]:
    failed = sum(1 for _, trace in rows if trace["label"] != "clean")
    total = len(rows)
    frac = Fraction(failed, total)
    clean = 1 - frac
    return {
        "clean_rows": total - failed,
        "failed_rate": round(float(frac), 9),
        "failed_rows": failed,
        "rows": total,
        "scaled_weight_clean": round(float(2 * clean), 9),
        "scaled_weight_failed": round(float(2 * frac), 9),
        "weighting": (
            "a clean task carries 2*(1-p) and a failed task 2*p, where p is the marginal "
            "failed-call share of the full evaluation frame; on a one-clean/one-failed "
            "matched pair the weights sum to 2, so the row mean is the per-call estimand"
        ),
    }


def label_weight(label: str, frame: dict[str, Any]) -> float:
    key = "scaled_weight_clean" if label == "clean" else "scaled_weight_failed"
    return float(frame[key])


def weighted_losses(
    rows: list[Row], preds: list[list[Violation]], profile: str, frame: dict[str, Any]
) -> list[float]:
    out = []
    for (_, trace), pred in zip(rows, preds, strict=True):
        out.append(task_loss(x.gold_of(trace), pred, profile) * label_weight(trace["label"], frame))
    return out


def weighted_mean(values: list[float]) -> dict[str, Any]:
    return {"mean": round(sum(values) / len(values), 6), "n": len(values)}


def comparison_test(
    model: list[float], comparator: list[float], clusters: list[str], comparator_name: str
) -> dict[str, Any]:
    """Registered H13 comparison on prevalence-weighted losses."""
    test = cluster_interval(model, comparator, clusters, LEVEL, resamples=RESAMPLES)
    diffs = [
        a - b
        for a, b in zip(
            recipe_means(model, clusters), recipe_means(comparator, clusters), strict=True
        )
    ]
    p = sign_flip(diffs)
    test["comparator"] = comparator_name
    test["minimum_detectable_difference"] = detectable(diffs, ALPHA / TESTS)
    test["power_for_detectable_difference"] = POWER
    test["second_readings"] = second_readings(model, comparator, clusters, LEVEL)
    test["sign_flip_p"] = p
    if p < ALPHA / TESTS and test["outcome"] == "below":
        test["verdict"] = "supported"
    elif p < ALPHA / TESTS and test["outcome"] == "above":
        test["verdict"] = "reversed"
    else:
        test["verdict"] = "not_separated"
    return test


def reconcile_sessions(
    task_ids: list[str], logs: list[dict[str, Any]], arm: str, allow_legacy: bool = True
) -> dict[str, Any]:
    """Mechanical coverage of completion rows by closed session records.

    Sessions written before the corrective enforcement did not carry their start row. The two
    p13 legacy starts above are the already-disclosed checkpoint facts for registered VM
    evidence only; hosted evidence never inherits them. Any other session without a start
    index makes the accounting incomplete rather than being guessed.
    """
    covered: set[int] = set()
    unknown: list[int] = []
    overlapping: list[int] = []
    out_of_range: list[int] = []
    logged_tasks = 0
    for index, log in enumerate(logs):
        try:
            count = int(log.get("tasks", 0))
        except (TypeError, ValueError):
            count = 0
        logged_tasks += count
        start = log.get("start_task_index")
        if start is None and allow_legacy:
            start = LEGACY_SESSION_STARTS.get(arm, {}).get(index)
        try:
            start = int(start) if start is not None else None
        except (TypeError, ValueError):
            start = None
        if start is None or start < 0:
            unknown.append(index)
            continue
        end = start + count
        if end > len(task_ids):
            out_of_range.append(index)
        interval = set(range(start, min(end, len(task_ids))))
        if covered & interval:
            overlapping.append(index)
        covered.update(interval)
    unlogged_positions = [index for index in range(len(task_ids)) if index not in covered]
    incomplete = bool(unknown or overlapping or out_of_range)
    if incomplete:
        status = "incomplete; a manifest must be refused"
    elif unlogged_positions:
        status = (
            "explicit; listed completion rows are outside closed sessions and excluded "
            "from effort sums"
        )
    else:
        status = "closed; every completion row is in a logged session"
    return {
        "completion_rows": len(task_ids),
        "overlapping_session_indices": overlapping,
        "out_of_range_session_indices": out_of_range,
        "session_tasks_logged": logged_tasks,
        "sessions": len(logs),
        "status": status,
        "unlogged_positions": [index + 1 for index in unlogged_positions],
        "unlogged_rows": len(unlogged_positions),
        "unlogged_task_ids": [task_ids[index] for index in unlogged_positions],
        "unknown_session_start_indices": unknown,
    }


def reconciliation_is_explicit(got: dict[str, Any]) -> bool:
    return not (
        got["unknown_session_start_indices"]
        or got["overlapping_session_indices"]
        or got["out_of_range_session_indices"]
    )


def _decoding_bound(decoding: dict[str, Any], threads: int) -> bool:
    want = dict(REGISTERED_DECODING, threads=threads)
    return all(decoding.get(key) == value for key, value in want.items())


def _effort_bound(
    effort: dict[str, Any], sessions: list[dict[str, Any]], recon: dict[str, Any]
) -> bool:
    try:
        return all(
            (
                effort.get("completion_tokens")
                == sum(int(item["completion_tokens"]) for item in sessions),
                effort.get("cpu_seconds")
                == round(sum(float(item["cpu_seconds"]) for item in sessions), 1),
                effort.get("peak_rss_mb") == max(float(item["peak_rss_mb"]) for item in sessions),
                effort.get("prompt_tokens") == sum(int(item["prompt_tokens"]) for item in sessions),
                effort.get("sessions") == len(sessions),
                effort.get("unlogged_rows") == recon["unlogged_rows"],
                effort.get("wall_seconds")
                == round(sum(float(item["wall_seconds"]) for item in sessions), 1),
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def _session_provenance_bound(
    sessions: list[dict[str, Any]],
    arm: str,
    threads: int,
    task_ids: list[str],
    allow_legacy: bool = True,
) -> bool:
    """Session metadata binding; only registered VM p13 may use the two legacy waivers."""
    legacy_missing = 2 if allow_legacy and arm == "ext14_qwen14b_q4_p13" else 0
    required = (
        "decoding",
        "end_task_index_exclusive",
        "first_task_id",
        "git_head_end",
        "git_head_start",
        "git_tree_dirty_end",
        "git_tree_dirty_start",
        "last_task_id",
        "model_file_sha256",
        "start_task_index",
    )
    for index, item in enumerate(sessions):
        if item.get("threads") != threads:
            return False
        if any(key not in item for key in required):
            if index < legacy_missing:
                continue
            return False
        if index < legacy_missing and "start_task_index" not in item:
            continue
        try:
            start = int(item["start_task_index"])
            end = int(item["end_task_index_exclusive"])
            count = int(item.get("tasks", 0))
        except (TypeError, ValueError):
            return False
        decoding = item.get("decoding", {})
        if (
            end != start + count
            or item["model_file_sha256"] != MODEL_FILE["file_sha256"]
            or not isinstance(item["git_head_start"], str)
            or not isinstance(item["git_head_end"], str)
            or not isinstance(item["git_tree_dirty_start"], bool)
            or not isinstance(item["git_tree_dirty_end"], bool)
            or not _decoding_bound(decoding, threads)
        ):
            return False
        if count:
            if start >= len(task_ids) or end > len(task_ids):
                return False
            if (
                item["first_task_id"] != task_ids[start]
                or item["last_task_id"] != task_ids[end - 1]
            ):
                return False
        elif item["first_task_id"] is not None or item["last_task_id"] is not None:
            return False
    return True


def _load_bound_arm(
    folder: Path, name: str, rows: list[Row], role: str, threads: int
) -> tuple[dict, list[str]] | None:
    """Manifest and raw completions, or None unless every registered binding holds."""
    manifest_path = folder / "manifest.json"
    completions = folder / "completions.jsonl"
    if not manifest_path.is_file() or not completions.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
        raw = completions.read_bytes()
        lines = [json.loads(line) for line in raw.decode().splitlines()]
    except (ValueError, UnicodeDecodeError):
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
    raws = [line.get("completion") for line in lines]
    if not all(isinstance(raw, str) for raw in raws):
        return None
    return manifest, raws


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


def model_block(
    name: str,
    manifest: dict,
    raws: list[str],
    rows: list[Row],
    comparator_preds: dict[str, list[list[Violation]]],
    frame: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[list[Violation]]]:
    parsed = [parse_completion(raw) for raw in raws]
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
        lines = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    except (ValueError, UnicodeDecodeError):
        return {"status": "invalid checkpoint: malformed JSONL; not a result and not scored"}
    ids = [line.get("task_id") for line in lines]
    want = [trace["trace_id"] for _, trace in rows]
    sessions_path = folder / "sessions.jsonl"
    sessions = []
    if sessions_path.is_file():
        sessions = [
            json.loads(line) for line in sessions_path.read_text().splitlines() if line.strip()
        ]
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
            parsed_manifest = json.loads(raw["manifest"].decode())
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


def build(evidence: Path = EVIDENCE, evidence13: Path = EVIDENCE_13) -> dict[str, Any]:
    rows = sample(evidence13)
    eval_rows = load_frame("eval", evidence13)
    frame = prevalence(eval_rows)
    comparator_preds = {
        "flag_nothing": predictions(rows, x.flag_nothing),
        "schema_only": predictions(rows, x.schema_only),
    }
    comparator_blocks = {}
    for name, preds in comparator_preds.items():
        comparator_blocks[name] = {
            "balanced_sample": arm_block(rows, preds),
            "prevalence_weighted": {
                profile: weighted_mean(weighted_losses(rows, preds, profile, frame))
                for profile in PROFILES
            },
        }
    checkpoints: dict[str, Any] = {}
    models: dict[str, Any] = {}
    preds_by_arm: dict[str, list[list[Violation]]] = {}
    tests: dict[str, Any] = {}
    unmet: list[str] = []
    for name in MODEL_ARMS:
        loaded = load_arm(evidence / "eval" / name, name, rows)
        if loaded is None:
            unmet.append(f"model arm {name}: no finished, pinned completions file")
            partial = checkpoint_block(evidence / "eval" / name, rows, name)
            if partial is not None:
                checkpoints[name] = partial
            continue
        models[name], model_tests, preds_by_arm[name] = model_block(
            name, loaded[0], loaded[1], rows, comparator_preds, frame
        )
        hosted = hosted_reproduction(evidence, name, rows, loaded[1])
        models[name]["hosted_reproduction"] = hosted
        models[name]["hosted_reproduction_status"] = (
            "strict descriptive hosted reproduction admitted"
            if hosted is not None
            else (
                "no strict hosted artifact admitted; null does not mean no hosted measurement "
                "occurred, and hosted_run_accounting records any archived legacy artifacts"
            )
        )
        tests.update(model_tests)
    audit, joined, audit_unmet = read_audit(evidence, rows)
    human_result = _read_human_audit(evidence, rows, joined)
    human_audit = None if human_result is None else human_result[0]
    scoring_joined = joined
    if audit_unmet:
        unmet.append(audit_unmet)
    if human_result is None:
        if audit is not None:
            unmet.append(HUMAN_AUDIT_UNAVAILABLE)
        else:
            unmet.append("registered human audit: unavailable; no human labels file")
    else:
        scoring_joined = human_result[1]
        unmet.append(
            "registered human audit timing: a complete human audit is present, but its "
            "post-publication labels do not satisfy the frozen pre-scoring audit boundary"
        )
    audit_scoring = None
    if scoring_joined:
        audit_scoring = audit_subset_block(
            rows, scoring_joined, {**comparator_preds, **preds_by_arm}
        )
        if human_result is not None:
            audit_scoring["gold_source"] = (
                "post-publication human audit labels from "
                "evidence/external14/audit/human_labels.jsonl"
            )
    card: dict[str, Any] = {
        "alpha": ALPHA,
        "audit": audit,
        "checkpoints": checkpoints,
        "audit_scoring": audit_scoring,
        "comparators": comparator_blocks,
        "frame": {
            "eval": frame_block("eval", eval_rows, evidence13),
            "prevalence": frame,
        },
        "hosted_run_accounting": hosted_archive_accounting(evidence),
        "interval_level": round(LEVEL, 6),
        "label_source": (
            "the leaderboard checker, with a 50-row blinded agent audit beside it; the audit "
            "does not replace the registered gold labels and is not the registered human audit"
        ),
        "minimum_detectable_difference_method": (
            "normal approximation at power 0.8 over question-level paired differences; "
            "proctor_eval.stress12.detectable"
        ),
        "models": models,
        "prompt_comparison": prompt_comparison(rows, preds_by_arm, frame),
        "post_hoc_to": ["1.0.0", "1.1.0", "1.2.0", "1.3.0"],
        "power_for_detectable_difference": POWER,
        "protocol": PROTOCOL,
        "sample": {
            "items_limit": EVAL_ITEMS,
            "labels": label_counts(rows),
            "seed": EVAL_SAMPLE_SEED,
            "task_list_sha256": task_list_sha256(rows),
            "tasks": len(rows),
        },
        "sources": x.SOURCES,
        "tests": tests,
        "tests_in_family": TESTS,
        "unit": "question (item_id); intervals resample whole matched pairs",
        "unmet": unmet,
    }
    if human_audit is not None:
        card["label_source"] = (
            "the leaderboard checker, with a 50-row blinded historical agent audit and a "
            "separate post-publication human audit beside it; neither audit replaces the "
            "registered gold labels, and the late human audit is descriptive rather than a "
            "satisfaction of the frozen pre-scoring timing boundary"
        )
        card["human_audit"] = human_audit
    card["published"] = published(card)
    return card


def published(card: dict[str, Any]) -> dict[str, Any]:
    """Display figures the README may quote. Nothing here is input to a test."""
    out: dict[str, Any] = {
        "interval_level_percent": round(100 * card["interval_level"], 2),
        "sample_tasks": card["sample"]["tasks"],
        "tests": card["tests_in_family"],
    }
    frame = card["frame"]["prevalence"]
    out["frame_failed_rows"] = frame["failed_rows"]
    out["frame_rows"] = frame["rows"]
    out["frame_failed_rate"] = round(frame["failed_rate"], 4)
    for name, block in card["comparators"].items():
        for profile in PROFILES:
            out[f"{name}_{profile}_weighted"] = round(
                block["prevalence_weighted"][profile]["mean"], 4
            )
            out[f"{name}_{profile}_balanced"] = round(block["balanced_sample"][profile]["mean"], 4)
    for name, block in card["models"].items():
        out[f"{name}_parse_misses"] = block["parse_misses"]
        effort = block["manifest"].get("effort", {})
        for key in (
            "completion_tokens",
            "cpu_seconds",
            "gpu",
            "peak_rss_mb",
            "prompt_tokens",
            "usd",
            "wall_seconds",
        ):
            if key in effort:
                out[f"{name}_{key}"] = effort[key]
        for profile in PROFILES:
            out[f"{name}_{profile}_weighted"] = round(
                block["prevalence_weighted"][profile]["mean"], 4
            )
            for comparator in COMPARATORS:
                test = card["tests"][f"h13_{name}_{profile}_{comparator}"]
                prefix = f"h13_{name}_{profile}_{comparator}"
                for key in ("diff", "lo", "hi", "minimum_detectable_difference"):
                    out[f"{prefix}_{key}"] = round(test[key], 4)
        control = card["tests"][f"h14_{name}"]
        out[f"h14_{name}_failed_only"] = control["failed_only_flagged"]
        out[f"h14_{name}_passed_only"] = control["passed_only_flagged"]
    if card["audit"] is not None:
        out["audit_rows"] = card["audit"]["rows"]
        out["audit_exact_agree"] = card["audit"]["agreement_exact"]["agree"]
        out["audit_exact_clear"] = card["audit"]["agreement_exact"]["clear"]
        out["audit_exact_rate"] = card["audit"]["agreement_exact"]["rate"]
        out["audit_unclear"] = card["audit"]["unclear"]
    if card.get("human_audit") is not None:
        out["human_audit_exact_agree"] = card["human_audit"]["agreement_exact"]["agree"]
        out["human_audit_exact_clear"] = card["human_audit"]["agreement_exact"]["clear"]
        out["human_audit_exact_rate"] = card["human_audit"]["agreement_exact"]["rate"]
    return out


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
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"blind mapping is not readable JSON: {exc}") from exc
    expected = blind_mapping(rows)
    if data != expected:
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
    given = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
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


def render(card: dict[str, Any]) -> str:
    return json.dumps(card, indent=2, sort_keys=True) + "\n"


def write_cases(evidence: Path = EVIDENCE, evidence13: Path = EVIDENCE_13) -> Path:
    return audit14.write_cases(evidence, audit14.audit_rows(sample(evidence13)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.external14")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("card")
    sub.add_parser("check")
    sub.add_parser("write-cases")
    pin = sub.add_parser("pin")
    pin.add_argument("arm", choices=tuple(MODEL_ARMS))
    dump = sub.add_parser("dump")
    dump.add_argument(
        "--blind",
        action="store_true",
        help="export opaque blind ids and omit labels, item ids and generator names",
    )
    dump.add_argument(
        "--map-out", type=Path, help="private blind scoring map, outside the repository"
    )
    score = sub.add_parser("score")
    score.add_argument("path", type=Path)
    score.add_argument("--blind-map", type=Path, help="private mapping written by dump --blind")
    args = parser.parse_args(argv)
    if args.command == "pin":
        url = f"https://huggingface.co/{MODEL_FILE['repo']}/resolve/{MODEL_FILE['revision']}/{MODEL_FILE['file']}"
        print(f"{url} {MODEL_FILE['file_sha256']}")
        return
    if args.command == "write-cases":
        print(write_cases())
        return
    if args.command == "score":
        scored = score_predictions(args.path, blind_map=args.blind_map)
        print(json.dumps(scored, indent=2, sort_keys=True))
        return
    if args.command == "dump":
        rows = sample()
        if args.blind:
            if args.map_out is None:
                parser.error("dump --blind requires --map-out outside the repository")
            write_blind_mapping(args.map_out, rows)
            for blind_id, (item, trace) in blinded_rows(rows):
                row = {
                    "call": trace["call"],
                    "request": item["question"],
                    "task_id": blind_id,
                    "tools": item["tools"],
                }
                print(json.dumps(row, sort_keys=True))
            return
        for item, trace in rows:
            row = {
                "call": trace["call"],
                "generator": trace["generator"],
                "label": trace["label"],
                "request": item["question"],
                "task_id": trace["trace_id"],
                "tools": item["tools"],
            }
            print(json.dumps(row, sort_keys=True))
        return
    text = render(build())
    if args.command == "card":
        CARD.write_text(text)
        print(f"wrote {CARD.name}")
        return
    if not CARD.is_file():
        raise SystemExit(f"{CARD.name} does not exist; run the card command")
    if CARD.read_text() != text:
        raise SystemExit(f"{CARD.name} does not regenerate from the tree")
    print(f"{CARD.name} regenerates")


if __name__ == "__main__":
    sys.exit(main())
