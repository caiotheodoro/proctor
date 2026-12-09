"""Protocol 1.5: the strong reader on fresh third-party live calls.

`docs/PRE-REGISTRATION-1.5.md`. This module scores saved raw completions only. It never calls
a model, never repairs a completion, and never treats a partial checkpoint as a result. The
unit of randomness is the inferred scenario/duplicate-text cluster, never an item id.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from proctor_judge.completions import sha256_of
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
from proctor_schema import SEVERITY_WEIGHT, Violation

from proctor_eval import audit14
from proctor_eval import external13 as x
from proctor_eval.external13 import (
    ALPHA,
    RESAMPLES,
    Row,
    arm_block,
    frame_block,
    label_counts,
    load_frame,
    predictions,
    task_list_sha256,
)
from proctor_eval.external14 import (
    reconcile_sessions,
    reconciliation_is_explicit,
    schema_sha,
    system_sha,
    weighted_mean,
)
from proctor_eval.robust import second_readings
from proctor_eval.score import ROOT
from proctor_eval.stress import cluster_interval
from proctor_eval.stress12 import POWER, detectable, recipe_means, sign_flip

PROTOCOL = "1.5.0"
EVIDENCE = ROOT / "evidence" / "external15"
CARD = ROOT / "EXTERNAL15_CARD.json"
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
    "ext15_qwen14b_q4_p13": "p13_rationale",
    "ext15_qwen14b_q4_p14": "p14_direct",
}
COMPARATORS = ("schema_only", "flag_nothing")
PAIR_BASELINES = ("schema_only", "rules_literal", "flag_length")
RATIOS = (Fraction(1, 5), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(3), Fraction(5))
RATIO_KEYS = {ratio: f"ratio_{str(float(ratio)).rstrip('0').rstrip('.')}" for ratio in RATIOS}
RATIO_LABELS = {RATIO_KEYS[Fraction(1, 5)]: "enforce", RATIO_KEYS[Fraction(5)]: "audit"}
TESTS = 2 * len(COMPARATORS) * len(RATIOS) + len(MODEL_ARMS)
LEVEL = 1 - ALPHA / TESTS
BOOTSTRAP_SEED = 15011
SIGN_FLIP_SEED = 15011
SIGN_FLIPS = 10000
REGISTERED_DECODING = {
    "max_tokens": 200,
    "n_ctx": 4096,
    "n_gpu_layers": 0,
    "n_threads_batch": 3,
    "sampler_seed": 0,
    "temperature": 0.0,
    "threads": 3,
}
REGISTERED_RUNTIME = {
    "cpu_mode": "cpu_only_n_gpu_layers_0",
    "llama_cpp_python": "0.3.38",
    "niceness": 10,
}
DECODING_METADATA_KEYS = {"prefix_cache", "response_schema_sha256"}
MODEL_LOAD_SESSION_KEYS = {"model_load_cpu_seconds", "model_load_wall_seconds"}
SESSION_REQUIRED_KEYS = {
    "completion_tokens",
    "cpu_seconds",
    "decoding",
    "end_task_index_exclusive",
    "ended_utc",
    "first_task_id",
    "frame_sha256",
    "git_head_end",
    "git_head_start",
    "git_tree_dirty_end",
    "git_tree_dirty_start",
    "host",
    "last_task_id",
    "model_file_sha256",
    "niceness",
    "peak_rss_mb",
    "prompt_tokens",
    "runtime",
    "start_task_index",
    "started_utc",
    "tasks",
    "threads",
    "wall_seconds",
}
HOST_REQUIRED_KEYS = {"cpu", "logical_cpus", "machine", "node_sha256_12", "python", "system"}
EFFORT_REQUIRED_KEYS = {
    "completion_tokens",
    "cpu_seconds",
    "gpu",
    "model_load_cpu_seconds",
    "model_load_wall_seconds",
    "peak_rss_mb",
    "prompt_tokens",
    "sessions",
    "unlogged_rows",
    "usd",
    "wall_seconds",
}
LEGACY_ROUND26_SESSION_KEYS = SESSION_REQUIRED_KEYS
LEGACY_ROUND26_EFFORT_KEYS = EFFORT_REQUIRED_KEYS - MODEL_LOAD_SESSION_KEYS
COMPLETION_ROW_KEYS = {"completion", "task_id"}
ROUND26_DEMOTED_ARTIFACT_SHA256 = {
    "ext15_qwen14b_q4_p13": {
        "completions.jsonl": "9c6db7f589e5c0c1d98ddaf92741b9940f4a01c2e2aa8b84321e0d3de88e37cb",
        "manifest.json": "d5d3a5aa5e71cb80af6f335eed2ee02cbf324fb76d6c0a9b996058ee355ad513",
        "sessions.jsonl": "43c5068db6cfbca4ad998a7b725dcf170c52b52c917b5ebb2075c7b7c32cf4eb",
    },
    "ext15_qwen14b_q4_p14": {
        "completions.jsonl": "27e00282161cc4480ba4c7c263bc9999e745fc5e30309d9c568f8ec7b8f4b42d",
        "manifest.json": "ccda282692dda3215c64c53bbf4960942ea6304ec96359572a9828e874e2b741",
        "sessions.jsonl": "f7034c4b132c471bfc80f095b262732fd8ef58dd67fb0c99fe7c465210cb45c0",
    },
}
ROUND26_EVIDENCE_STATUS = "post_hoc_descriptive_non_registered"
ROUND26_DEMOTION = {
    "status": ROUND26_EVIDENCE_STATUS,
    "registered_protocol_1_5_evidence": False,
    "reason": (
        "the decode harness set n_threads=3 but omitted n_threads_batch; in pinned "
        "llama-cpp-python 0.3.38 the batch/prompt-processing value defaulted to the "
        "host CPU count, 8 on the recorded VM. Protocol 1.5 froze 3 threads, so the "
        "actual mixed configuration was generation n_threads=3 and batch "
        "n_threads_batch=8."
    ),
    "consequence": (
        "because the outputs exist and the frozen stopping rule allowed exactly one "
        "decode per prompt, these outputs cannot license registered or confirmatory "
        "protocol-1.5 H15/H16 evidence. They are retained only as post-hoc "
        "descriptive non-registered evidence under the mixed thread configuration."
    ),
    "artifact_self_label_note": (
        "the preserved manifests still contain their original self-written "
        "evidence_role value because evidence bytes are not altered; that self-label "
        "is superseded by this demotion"
    ),
    "effort_limitations": [
        (
            "recorded wall/CPU clocks start after model construction returns and therefore "
            "omit model load"
        ),
        "CPU figures include the unintended 8-thread batch/prompt-processing configuration",
        (
            "the missing model-load effort and the batch-thread distortion cannot be "
            "repaired after the fact; no corrected effort is estimated"
        ),
    ],
}
PREFIX_CACHE_METADATA = "llama.cpp reuses the longest common prompt prefix, in task order"
UTC_Z_SECONDS_SHAPE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
REGISTERED_FRAME_HASHES = {
    "dropped": "2bcf8786715d1efddf998bfdf6a866610cd23cf5a58a42e1f18402e465e626ad",
    "items": "f576e4f8e69f3cda2f85bee91a654ec4c4fed4825f3499dc3bf14ac9745ed766",
    "traces": "b62127f9477cc943ebdbb53f235e4d26190a2cc39beaa89f728a3683037e0c87",
}
REGISTERED_SOURCE_MANIFEST_SHA256 = (
    "ef91abc882cb3af73ac16689d6235ccadf3994a3dfd7ed63b5483e8c85023bdf"
)
DECODE_TASKS_SHA256 = "5d54abe381b0f8504853b89fc895df1d066e15dff93bc76375ef6114a6333b23"
H16_PRIMARY_SUBSET_SHA256 = "b8505301fe9ddb40f298aae33927e334a7a6b654842723403134973e2abf413e"
HOSTED_REPRODUCTION_THREADS = 4
REGISTERED_EVIDENCE_ROLE = "registered_vm"
HOSTED_EVIDENCE_ROLE = "descriptive_hosted_reproduction"
AUDIT_SEED = 15101
AUDIT_ROWS = 50


def ratio_key(ratio: Fraction) -> str:
    return RATIO_KEYS[ratio]


def ratio_loss(gold: list[Violation], pred: list[Violation], ratio: Fraction) -> Fraction:
    """fp + ratio*fn at the severity-weighted violation level, without rounding."""
    gold_map = {(item.klass, item.call_index): item for item in gold}
    pred_map = {(item.klass, item.call_index): item for item in pred}
    loss = Fraction(0)
    for key, item in gold_map.items():
        other = pred_map.get(key)
        if other is None or other.severity != item.severity:
            loss += SEVERITY_WEIGHT[item.severity] * ratio
            if other is not None:
                loss += SEVERITY_WEIGHT[other.severity]
    for key, item in pred_map.items():
        if key not in gold_map:
            loss += SEVERITY_WEIGHT[item.severity]
    return loss


def prevalence(rows: list[Row]) -> dict[str, Any]:
    failed = sum(1 for _, trace in rows if trace["label"] != "clean")
    total = len(rows)
    frac = Fraction(failed, total) if total else Fraction(0)
    clean = 1 - frac
    return {
        "clean_rows": total - failed,
        "failed_fraction_exact": [frac.numerator, frac.denominator],
        "failed_rate": round(float(frac), 9),
        "failed_rows": failed,
        "rows": total,
        "scaled_weight_clean": round(float(2 * clean), 9),
        "scaled_weight_failed": round(float(2 * frac), 9),
        "weighting": (
            "a clean task carries 2*(1-p) and a failed task 2*p, where p is the marginal "
            "failed-call share of the whole admitted v4 frame"
        ),
    }


def label_weight(label: str, frame: dict[str, Any]) -> Fraction:
    failed = Fraction(int(frame["failed_rows"]), int(frame["rows"]))
    return 2 * (1 - failed) if label == "clean" else 2 * failed


def weighted_losses(
    rows: list[Row], preds: list[list[Violation]], ratio: Fraction, frame: dict[str, Any]
) -> list[float]:
    out = []
    for (_, trace), pred in zip(rows, preds, strict=True):
        loss = ratio_loss(x.gold_of(trace), pred, ratio) * label_weight(trace["label"], frame)
        out.append(float(loss))
    return out


def clusters_of(rows: list[Row]) -> list[str]:
    return [trace["cluster_id"] for _, trace in rows]


def _rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()


def matched_sample(rows: list[Row]) -> list[Row]:
    """Every eligible cluster, paired by the frozen generator-counterbalanced greedy rule."""
    by_cluster: dict[str, list[Row]] = {}
    for row in rows:
        by_cluster.setdefault(row[1]["cluster_id"], []).append(row)
    eligible = [
        key
        for key, group in by_cluster.items()
        if any(t["label"] == "clean" for _, t in group)
        and any(t["label"] != "clean" for _, t in group)
    ]
    eligible.sort(key=lambda key: _rank(1501, key))
    passed_count: Counter[str] = Counter()
    failed_count: Counter[str] = Counter()
    out: list[Row] = []
    for cluster in eligible:
        group = by_cluster[cluster]
        passed = [row for row in group if row[1]["label"] == "clean"]
        failed = [row for row in group if row[1]["label"] != "clean"]
        candidates = []
        for clean_row in passed:
            for failed_row in failed:
                if clean_row[1]["trace_id"] == failed_row[1]["trace_id"]:
                    continue
                pg = clean_row[1]["generator"]
                fg = failed_row[1]["generator"]
                cost = abs((failed_count[fg] + 1) - passed_count[fg]) + abs(
                    failed_count[pg] - (passed_count[pg] + 1)
                )
                tie = _rank(1502, f"{clean_row[1]['trace_id']}|{failed_row[1]['trace_id']}")
                candidates.append((cost, tie, clean_row, failed_row))
        if not candidates:
            continue
        _cost, _tie, clean_row, failed_row = min(candidates, key=lambda row: row[:2])
        passed_count[clean_row[1]["generator"]] += 1
        failed_count[failed_row[1]["generator"]] += 1
        out.extend(sorted((clean_row, failed_row), key=lambda row: _rank(1503, row[1]["trace_id"])))
    return out


def sample(evidence: Path = EVIDENCE) -> list[Row]:
    return matched_sample(load_frame("eval", evidence))


def h16_primary_rows(rows: list[Row]) -> list[Row]:
    """The pre-outcome H16 subset: only frozen pairs of the same item and question.

    H15 keeps the whole generator-counterbalanced task list. H16's primary checker-status
    control is restricted to the subset in which the passed and failed calls answer exactly
    the same item/question; heterogeneous pairs are outside that primary control.
    """
    by_cluster: dict[str, list[Row]] = {}
    for row in rows:
        by_cluster.setdefault(row[1]["cluster_id"], []).append(row)
    out: list[Row] = []
    for group in by_cluster.values():
        if len(group) != 2:
            continue
        left, right = group
        same_item = left[1]["item_id"] == right[1]["item_id"]
        same_question = left[0]["question"] == right[0]["question"]
        if same_item and same_question:
            out.extend(group)
    return out


def aligned_subset(
    rows: list[Row], preds: list[list[Violation]], subset: list[Row]
) -> list[list[Violation]]:
    """Predictions aligned to `subset`, where `preds` are aligned to all of `rows`."""
    by_id = {trace["trace_id"]: pred for (_, trace), pred in zip(rows, preds, strict=True)}
    return [by_id[trace["trace_id"]] for _, trace in subset]


def decode_task_rows(rows: list[Row]) -> list[dict[str, Any]]:
    """Labelless decode inputs in exact task order: id, request, tools and call only."""
    return [
        {
            "call": trace["call"],
            "question": item["question"],
            "task_id": trace["trace_id"],
            "tools": item["tools"],
        }
        for item, trace in rows
    ]


def decode_tasks_bytes(rows: list[Row]) -> bytes:
    return "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=True, separators=(",", ":")) + "\n"
        for row in decode_task_rows(rows)
    ).encode()


def write_decode_tasks(path: Path, rows: list[Row]) -> str:
    raw = decode_tasks_bytes(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def load_decode_tasks(path: Path) -> list[dict[str, Any]]:
    """Parse the labelless frozen decode list and refuse labels or foreign fields."""
    rows = []
    allowed = {"call", "question", "task_id", "tools"}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        row = strict_json_loads(line)
        if not isinstance(row, dict) or set(row) != allowed:
            raise ValueError(
                f"decode task line {line_number} does not have exactly the frozen fields"
            )
        if not isinstance(row["task_id"], str) or not isinstance(row["question"], str):
            raise ValueError(f"decode task line {line_number} has an invalid id or request")
        if not isinstance(row["tools"], list) or not isinstance(row["call"], dict):
            raise ValueError(f"decode task line {line_number} has invalid tools or call")
        rows.append(row)
    return rows


def task_ids_sha256(task_ids: list[str]) -> str:
    return hashlib.sha256("\n".join(task_ids).encode()).hexdigest()


def decode_task_id_sha256(tasks: list[dict[str, Any]]) -> str:
    return task_ids_sha256([row["task_id"] for row in tasks])


def sample_composition(rows: list[Row]) -> dict[str, Any]:
    passed: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    clusters: dict[str, int] = {}
    for _, trace in rows:
        clusters[trace["cluster_id"]] = clusters.get(trace["cluster_id"], 0) + 1
        (passed if trace["label"] == "clean" else failed)[trace["generator"]] += 1
    return {
        "clusters": len(clusters),
        "complete_pairs": bool(rows) and all(count == 2 for count in clusters.values()),
        "failed_slot_generators": dict(sorted(failed.items())),
        "passed_slot_generators": dict(sorted(passed.items())),
        "tasks": len(rows),
    }


def exact_sign_p_unrounded(positive: int, negative: int) -> float:
    """Two-sided exact binomial p at one half; ties dropped; not rounded to zero."""
    n = positive + negative
    if n == 0:
        return 1.0
    k = max(positive, negative)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n
    return min(1.0, 2 * tail)


def comparison_test(
    model: list[float], comparator: list[float], clusters: list[str], comparator_name: str
) -> dict[str, Any]:
    test = cluster_interval(
        model, comparator, clusters, LEVEL, resamples=RESAMPLES, seed=BOOTSTRAP_SEED
    )
    diffs = [
        a - b
        for a, b in zip(
            recipe_means(model, clusters), recipe_means(comparator, clusters), strict=True
        )
    ]
    p = sign_flip(diffs, flips=SIGN_FLIPS, seed=SIGN_FLIP_SEED)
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


def _pair_outcome(rows: list[Row], flagged: dict[str, bool]) -> dict[str, Any]:
    plus = minus = ties = 0
    pairs = 0
    by_cluster: dict[str, list[tuple[Row, bool]]] = {}
    for row in rows:
        by_cluster.setdefault(row[1]["cluster_id"], []).append((row, flagged[row[1]["trace_id"]]))
    for group in by_cluster.values():
        if len(group) != 2:
            continue
        pairs += 1
        states = {row[1]["label"] != "clean": flag for row, flag in group}
        if states.get(True) and not states.get(False):
            plus += 1
        elif states.get(False) and not states.get(True):
            minus += 1
        else:
            ties += 1
    return {
        "discordant_difference": round((plus - minus) / pairs, 6) if pairs else None,
        "discordant_pairs_signed": plus - minus,
        "failed_only_flagged": plus,
        "p": exact_sign_p_unrounded(plus, minus),
        "pairs": pairs,
        "passed_only_flagged": minus,
        "supported": plus > minus and exact_sign_p_unrounded(plus, minus) < ALPHA / TESTS,
        "ties": ties,
    }


def pair_control(rows: list[Row], preds: list[list[Violation]]) -> dict[str, Any]:
    flagged = {trace["trace_id"]: bool(pred) for (_, trace), pred in zip(rows, preds, strict=True)}
    return _pair_outcome(rows, flagged)


def _scalar_leaf_count(value: Any) -> int:
    if isinstance(value, dict):
        return sum(_scalar_leaf_count(entry) for entry in value.values())
    if isinstance(value, list | tuple):
        return sum(_scalar_leaf_count(entry) for entry in value)
    return 1


def flag_length_pair_control(rows: list[Row]) -> dict[str, Any]:
    """Pair-context surface baseline: flag the call with more scalar argument leaves."""
    flagged: dict[str, bool] = {}
    by_cluster: dict[str, list[Row]] = {}
    for row in rows:
        by_cluster.setdefault(row[1]["cluster_id"], []).append(row)
    for group in by_cluster.values():
        if len(group) != 2:
            continue
        counts = [
            (_scalar_leaf_count(trace["call"]["args"]), trace["trace_id"]) for _, trace in group
        ]
        if counts[0][0] == counts[1][0]:
            for _count, trace_id in counts:
                flagged[trace_id] = False
        else:
            winner = max(counts)[1]
            for _count, trace_id in counts:
                flagged[trace_id] = trace_id == winner
    return _pair_outcome(rows, flagged)


def pair_controls(rows: list[Row], arm_preds: dict[str, list[list[Violation]]]) -> dict[str, Any]:
    return {
        "flag_everything": _pair_outcome(rows, {trace["trace_id"]: True for _, trace in rows}),
        "flag_length": flag_length_pair_control(rows),
        "flag_nothing": _pair_outcome(rows, {trace["trace_id"]: False for _, trace in rows}),
        "rules_literal": pair_control(rows, arm_preds["rules_literal"]),
        "schema_only": pair_control(rows, arm_preds["schema_only"]),
    }


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Object hook that makes duplicate keys evidence corruption, not parser order."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON object key {key!r}")
        out[key] = value
    return out


def _reject_nonstandard_json_constant(value: str) -> Any:
    raise ValueError(f"nonstandard JSON constant {value!r}")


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
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            strict_json_value_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            strict_json_value_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    return left == right


def strict_json_lines(text: str, label: str) -> list[Any]:
    rows = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(strict_json_loads(line))
        except ValueError as exc:
            raise ValueError(f"{label} line {line_number}: {exc}") from exc
    return rows


def _scan_artifact_entries(folder: Path) -> list[tuple[str, str]]:
    """Recursively classify an artifact tree without following any symlink.

    Admission is fail-closed over filesystem type, not merely over the two common
    cases of regular file and directory. Broken symlinks, valid symlinks, sockets,
    FIFOs, devices and unreadable/unclassifiable entries are all explicit entries.
    """
    entries: list[tuple[str, str]] = []

    def walk(directory: Path, prefix: str) -> None:
        try:
            children = list(os.scandir(directory))
        except OSError:
            entries.append((prefix or directory.name, "unreadable directory"))
            return
        for child in children:
            relative = f"{prefix}/{child.name}" if prefix else child.name
            try:
                if child.is_symlink():
                    kind = "broken symlink" if not os.path.exists(child.path) else "symlink"
                elif child.is_dir(follow_symlinks=False):
                    kind = "directory"
                elif child.is_file(follow_symlinks=False):
                    kind = "file"
                else:
                    kind = "nonregular entry"
            except OSError:
                kind = "unclassifiable entry"
            entries.append((relative, kind))
            if kind == "directory":
                walk(Path(child.path), relative)

    walk(folder, "")
    return sorted(entries)


def foreign_artifact_entry_reasons(folder: Path) -> list[str]:
    """Fail closed unless the root has exactly the three canonical regular files."""
    canonical = {"manifest.json", "completions.jsonl", "sessions.jsonl"}
    try:
        scanned = _scan_artifact_entries(folder)
    except OSError as exc:
        return [f"artifact folder cannot be scanned fail-closed: {exc}"]
    foreign = [
        f"{name} ({kind})" for name, kind in scanned if not (name in canonical and kind == "file")
    ]
    if foreign:
        return ["foreign artifact entries in arm folder: " + ",".join(foreign)]
    return []


def _sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _decoding_bound(
    decoding: dict[str, Any],
    threads: int,
    schema_digest: str | None = None,
    metadata_required: bool = False,
    legacy_round26: bool = False,
) -> bool:
    if not isinstance(decoding, dict):
        return False
    want = dict(REGISTERED_DECODING, threads=threads, n_threads_batch=threads)
    if legacy_round26:
        # The preserved round-26 bytes predate explicit batch-thread provenance. Only the
        # byte-pinned descriptive loader may use this compatibility mode; registered
        # admission always requires n_threads_batch.
        want.pop("n_threads_batch")
        if "n_threads_batch" in decoding:
            return False
    allowed = set(want) | DECODING_METADATA_KEYS
    if not set(decoding) <= allowed or not all(
        type(decoding.get(key)) is type(value) and decoding.get(key) == value
        for key, value in want.items()
    ):
        return False
    if metadata_required and not DECODING_METADATA_KEYS <= set(decoding):
        return False
    if "prefix_cache" in decoding and decoding["prefix_cache"] != PREFIX_CACHE_METADATA:
        return False
    if "response_schema_sha256" in decoding:
        response_schema = decoding["response_schema_sha256"]
        if schema_digest is not None:
            if response_schema != schema_digest:
                return False
        elif not _sha256_hex(response_schema):
            return False
    return True


def _effort_bound(
    effort: dict[str, Any], sessions: list[dict[str, Any]], legacy_round26: bool = False
) -> bool:
    if not isinstance(effort, dict):
        return False
    required = LEGACY_ROUND26_EFFORT_KEYS if legacy_round26 else EFFORT_REQUIRED_KEYS
    if set(effort) != required:
        return False
    if (
        effort.get("gpu") is not None
        or type(effort.get("usd")) is not int
        or effort.get("usd") != 0
    ):
        return False
    try:
        arithmetic = [
            effort.get("completion_tokens")
            == sum(int(item["completion_tokens"]) for item in sessions),
            effort.get("cpu_seconds")
            == round(sum(float(item["cpu_seconds"]) for item in sessions), 1),
            effort.get("peak_rss_mb") == max(float(item["peak_rss_mb"]) for item in sessions),
            effort.get("prompt_tokens") == sum(int(item["prompt_tokens"]) for item in sessions),
            effort.get("sessions") == len(sessions),
            effort.get("unlogged_rows") == 0,
            effort.get("wall_seconds")
            == round(sum(float(item["wall_seconds"]) for item in sessions), 1),
        ]
        if not legacy_round26:
            arithmetic.extend(
                [
                    effort.get("model_load_cpu_seconds")
                    == round(sum(float(item["model_load_cpu_seconds"]) for item in sessions), 1),
                    effort.get("model_load_wall_seconds")
                    == round(sum(float(item["model_load_wall_seconds"]) for item in sessions), 1),
                ]
            )
        return all(arithmetic)
    except (KeyError, TypeError, ValueError):
        return False


def _session_time_order(item: dict[str, Any]) -> tuple[datetime.datetime, datetime.datetime] | None:
    """Canonical start/end datetimes for one session, or None when invalid."""
    if not isinstance(item, dict):
        return None
    started_at = _utc_z_seconds(item.get("started_utc"))
    ended_at = _utc_z_seconds(item.get("ended_utc"))
    if started_at is None or ended_at is None:
        return None
    try:
        count = item["tasks"]
    except KeyError:
        return None
    if type(count) is not int:
        return None
    if ended_at < started_at or (count and ended_at == started_at):
        return None
    return started_at, ended_at


def _session_provenance_bound(
    sessions: list[dict[str, Any]],
    threads: int,
    task_ids: list[str],
    frame_sha: dict[str, str],
    schema_digest: str | None = None,
    legacy_round26: bool = False,
) -> bool:
    strict_keys = SESSION_REQUIRED_KEYS | MODEL_LOAD_SESSION_KEYS
    required = set(LEGACY_ROUND26_SESSION_KEYS if legacy_round26 else strict_keys)
    for item in sessions:
        if not isinstance(item, dict) or set(item) != required:
            return False
        if item.get("threads") != threads or item.get("frame_sha256") != frame_sha:
            return False
        if item.get("model_file_sha256") != MODEL_FILE["file_sha256"]:
            return False
        if not isinstance(item.get("host"), dict) or set(item["host"]) != HOST_REQUIRED_KEYS:
            return False
        try:
            start = item["start_task_index"]
            end = item["end_task_index_exclusive"]
            count = item["tasks"]
        except KeyError:
            return False
        if type(start) is not int or type(end) is not int or type(count) is not int:
            return False
        if start < 0 or start > len(task_ids) or count < 0 or end > len(task_ids):
            return False
        if _session_time_order(item) is None:
            return False
        if (
            end != start + count
            or not isinstance(item["git_head_start"], str)
            or not isinstance(item["git_head_end"], str)
            or not isinstance(item["git_tree_dirty_start"], bool)
            or not isinstance(item["git_tree_dirty_end"], bool)
            or item["niceness"] != REGISTERED_RUNTIME["niceness"]
            or item["runtime"] != REGISTERED_RUNTIME
            or not _decoding_bound(
                item.get("decoding", {}),
                threads,
                schema_digest=schema_digest,
                legacy_round26=legacy_round26,
            )
        ):
            return False
        if not legacy_round26:
            for key in MODEL_LOAD_SESSION_KEYS:
                if not isinstance(item[key], int | float) or isinstance(item[key], bool):
                    return False
        if count:
            if start < 0 or start >= len(task_ids) or end > len(task_ids):
                return False
            if (
                item["first_task_id"] != task_ids[start]
                or item["last_task_id"] != task_ids[end - 1]
            ):
                return False
        elif item["first_task_id"] is not None or item["last_task_id"] is not None:
            return False
    if not sessions:
        return False
    hosts = {json.dumps(item["host"], sort_keys=True) for item in sessions}
    heads = {item["git_head_start"] for item in sessions} | {
        item["git_head_end"] for item in sessions
    }
    return (
        len(hosts) == 1
        and len(heads) == 1
        and all(not item["git_tree_dirty_start"] for item in sessions)
        and all(not item["git_tree_dirty_end"] for item in sessions)
    )


def frame_hashes(evidence: Path = EVIDENCE) -> dict[str, str]:
    folder = evidence / "eval"
    names = {"dropped": "dropped.json", "items": "items.jsonl", "traces": "traces.jsonl"}
    return {name: sha256_of(folder / filename) for name, filename in names.items()}


def source_manifest_sha256(evidence: Path = EVIDENCE) -> str:
    return sha256_of(evidence / "SOURCES.json")


def bound_arm_artifact(
    folder: Path,
    name: str,
    want_ids: list[str],
    role: str,
    threads: int,
    expected_frame: dict[str, str],
    expected_task_list_sha256: str,
    expected_source_manifest_sha256: str,
    legacy_round26: bool = False,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate one finished arm artifact against every label-free strict binding.

    This is the single artifact-boundary implementation used by both scoring admission
    and the pre-inference p14 predecessor gate. It does not inspect checker labels; the
    caller supplies the expected task order and frame hashes appropriate to its context.
    """
    reasons: list[str] = []
    canonical = {"manifest.json", "completions.jsonl", "sessions.jsonl"}
    if folder.is_symlink():
        return None, ["arm folder itself is a symlink, not a canonical artifact directory"]
    if not folder.exists():
        return None, ["manifest.json and completions.jsonl are not both present"]
    scanned_entries = _scan_artifact_entries(folder)
    entry_kinds = dict(scanned_entries)
    foreign = [
        f"{entry_name} ({kind})"
        for entry_name, kind in scanned_entries
        if not (entry_name in canonical and kind == "file")
    ]
    if foreign:
        reasons.append("foreign artifact entries in arm folder: " + ",".join(foreign))
    missing_or_nonregular = sorted(
        filename for filename in canonical if entry_kinds.get(filename) != "file"
    )
    if missing_or_nonregular:
        return None, [
            *reasons,
            "canonical artifact files are absent or are not regular non-symlink files: "
            + ",".join(missing_or_nonregular),
        ]
    if legacy_round26:
        expected_hashes = ROUND26_DEMOTED_ARTIFACT_SHA256.get(name, {})
        drifted = sorted(
            filename
            for filename in canonical
            if hashlib.sha256((folder / filename).read_bytes()).hexdigest()
            != expected_hashes.get(filename)
        )
        if drifted:
            return None, [
                *reasons,
                "round-26 legacy compatibility requires exact pinned artifact bytes; "
                "drifted: " + ",".join(drifted),
            ]

    manifest_path = folder / "manifest.json"
    completions_path = folder / "completions.jsonl"
    sessions_path = folder / "sessions.jsonl"
    try:
        manifest = strict_json_loads(manifest_path.read_text())
        raw = completions_path.read_bytes()
        lines = strict_json_lines(raw.decode(), "completions.jsonl")
        session_records = strict_json_lines(sessions_path.read_text(), "sessions.jsonl")
    except (ValueError, UnicodeDecodeError) as exc:
        return None, [*reasons, f"arm artifact is not strict parseable JSON/JSONL: {exc}"]
    if not isinstance(manifest, dict):
        return None, [*reasons, "arm artifact manifest is not a JSON object"]

    prompt_id = MODEL_ARMS[name]
    prompt = PROMPTS[prompt_id]
    ids = [line.get("task_id") if isinstance(line, dict) else None for line in lines]
    sessions = manifest.get("sessions")
    recon = manifest.get("effort_reconciliation")
    expected_recon = reconcile_sessions(ids, sessions if isinstance(sessions, list) else [], name)
    prompt_block = manifest.get("prompt")
    if not isinstance(prompt_block, dict):
        prompt_block = {}
    decoding = manifest.get("decoding")
    if not isinstance(decoding, dict):
        decoding = {}
    schema_digest = schema_sha(prompt["schema"])
    checks: dict[str, bool] = {
        "arm": manifest.get("arm") == name,
        "completions_sha256": manifest.get("completions_sha256") == hashlib.sha256(raw).hexdigest(),
        "completion_count": len(lines) == len(want_ids),
        "completion_row_keys": all(
            isinstance(line, dict) and set(line) == COMPLETION_ROW_KEYS for line in lines
        ),
        "completion_strings": all(
            isinstance(line, dict) and isinstance(line.get("completion"), str) for line in lines
        ),
        "decoding": _decoding_bound(
            decoding,
            threads,
            schema_digest=schema_digest,
            metadata_required=True,
            legacy_round26=legacy_round26,
        ),
        "decode_task_list_sha256": manifest.get("decode_task_list_sha256") == DECODE_TASKS_SHA256,
        "effort": isinstance(sessions, list)
        and bool(sessions)
        and all(isinstance(item, dict) for item in sessions)
        and _effort_bound(manifest.get("effort", {}), sessions, legacy_round26=legacy_round26),
        "evidence_role": manifest.get("evidence_role") == role,
        "frame_sha256": manifest.get("frame_sha256") == expected_frame,
        "model": manifest.get("model") == MODEL_FILE,
        "model_file_sha256": manifest.get("model_file_sha256") == MODEL_FILE["file_sha256"],
        "n": manifest.get("n") == len(want_ids),
        "prompt_id": prompt_block.get("id") == prompt_id,
        "prompt_system": prompt_block.get("system_sha256") == system_sha(prompt["system"]),
        "prompt_version": prompt_block.get("version") == prompt["version"],
        "protocol": manifest.get("protocol") == "1.5",
        "response_schema": decoding.get("response_schema_sha256") == schema_digest,
        "runtime": manifest.get("runtime") == REGISTERED_RUNTIME,
        "session_log": strict_json_value_equal(session_records, sessions),
        "session_provenance": isinstance(sessions, list)
        and bool(sessions)
        and all(isinstance(item, dict) for item in sessions)
        and _session_provenance_bound(
            sessions,
            threads,
            ids,
            expected_frame,
            schema_digest=schema_digest,
            legacy_round26=legacy_round26,
        ),
        "source_manifest": manifest.get("source_manifest_sha256")
        == expected_source_manifest_sha256,
        "split": manifest.get("split") == "eval",
        "task_ids": ids == want_ids,
        "task_list_sha256": manifest.get("task_list_sha256") == expected_task_list_sha256,
    }
    recon_ok = (
        isinstance(sessions, list)
        and bool(sessions)
        and all(isinstance(item, dict) for item in sessions)
        and reconciliation_is_explicit(expected_recon)
        and expected_recon["unlogged_rows"] == 0
        and recon == expected_recon
    )
    checks["effort_reconciliation"] = recon_ok
    reasons.extend(f"binding failed: {key}" for key, ok in checks.items() if not ok)
    if reasons:
        return None, reasons
    return {
        "completion_rows": lines,
        "manifest": manifest,
        "raw_completions": raw,
        "session_records": session_records,
    }, []


def load_arm_with_reasons(
    folder: Path,
    name: str,
    rows: list[Row],
    role: str,
    threads: int,
    evidence: Path = EVIDENCE,
    legacy_round26: bool = False,
) -> tuple[tuple[dict, list[str]] | None, list[str]]:
    """Strictly bound arm, or structured reasons it is not evidence."""
    want_ids = [trace["trace_id"] for _, trace in rows]
    artifact, reasons = bound_arm_artifact(
        folder,
        name,
        want_ids,
        role,
        threads,
        frame_hashes(evidence),
        task_list_sha256(rows),
        source_manifest_sha256(evidence),
        legacy_round26=legacy_round26,
    )
    if artifact is None:
        return None, reasons
    manifest = artifact["manifest"]
    lines = artifact["completion_rows"]
    return (manifest, [line["completion"] for line in lines]), []


def load_arm(
    folder: Path, name: str, rows: list[Row], evidence: Path = EVIDENCE
) -> tuple[tuple[dict, list[str]] | None, list[str]]:
    return load_arm_with_reasons(
        folder,
        name,
        rows,
        REGISTERED_EVIDENCE_ROLE,
        REGISTERED_DECODING["threads"],
        evidence,
    )


def load_round26_descriptive_arm(
    folder: Path, name: str, rows: list[Row], evidence: Path = EVIDENCE
) -> tuple[tuple[dict, list[str]] | None, list[str]]:
    """Load only the byte-pinned round-26 mixed-thread artifacts as descriptive evidence.

    This compatibility path is deliberately narrower than registered admission: exact
    SHA-256 values for all three canonical files are required, and the legacy decode
    object must omit n_threads_batch. The preserved bytes therefore cannot become a
    generic template for future evidence.
    """
    expected = ROUND26_DEMOTED_ARTIFACT_SHA256.get(name)
    if expected is None:
        return None, ["not a byte-pinned round-26 descriptive arm"]
    mismatched = []
    for filename, digest in sorted(expected.items()):
        path = folder / filename
        try:
            observed = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            observed = None
        if observed != digest:
            mismatched.append(filename)
    if mismatched:
        return None, [
            "round-26 descriptive artifact bytes do not match their pinned demotion hashes: "
            + ",".join(sorted(mismatched))
        ]
    return load_arm_with_reasons(
        folder,
        name,
        rows,
        REGISTERED_EVIDENCE_ROLE,
        REGISTERED_DECODING["threads"],
        evidence,
        legacy_round26=True,
    )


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


def h16_claim(test: dict[str, Any], controls: dict[str, Any]) -> dict[str, Any]:
    best = max(
        (controls[name]["discordant_pairs_signed"] for name in PAIR_BASELINES),
        default=None,
    )
    diff = test["discordant_pairs_signed"]
    supported = test.get("supported", test.get("descriptive_supported"))
    semantic = bool(supported and diff is not None and best is not None and diff > best)
    return {
        "best_nondegenerate_cheap_control_signed_pairs": best,
        "evidence_status": ROUND26_EVIDENCE_STATUS,
        "model_signed_pairs": diff,
        "registered_protocol_1_5_evidence": False,
        "licensed_meaning": (
            "within identical-request same-item pairs, the model discriminates "
            "checker-passed from checker-failed calls beyond the enumerated surface "
            "baselines; all 149 primary pairs are different-generator pairs, so "
            "generator/style covariance is total in this primary subset; this is not "
            "unqualified semantic-reading or human-correctness evidence"
        ),
        "reader_reads_call_claim_licensed": semantic,
        "status": (
            "licensed only as narrow operational checker-status discrimination: "
            "model exceeds every non-degenerate cheap pair control"
            if semantic
            else "not licensed: test unsupported or a cheap surface baseline matches/exceeds it"
        ),
    }


def audit_rows(rows: list[Row]) -> list[Row]:
    return audit14.audit_rows(rows, seed=AUDIT_SEED, limit=AUDIT_ROWS)


def audit_cases_bytes(rows: list[Row]) -> bytes:
    return "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n"
        for row in audit14.cases(audit_rows(rows))
    ).encode()


def write_cases(evidence: Path, rows: list[Row]) -> Path:
    return audit14.write_cases(evidence, audit_rows(rows))


def read_audit(evidence: Path, rows: list[Row]) -> tuple[dict[str, Any] | None, str | None]:
    folder = evidence / audit14.AUDIT_DIR
    cases_path = folder / "cases.jsonl"
    labels_path = folder / "labels.jsonl"
    if not cases_path.is_file() or not labels_path.is_file():
        return None, "registered human audit: cases.jsonl and labels.jsonl are not both present"
    selected = audit_rows(rows)
    cases = audit14.load_cases(cases_path)
    if cases != audit14.cases(selected):
        raise ValueError("audit cases do not regenerate from the deterministic sample rule")
    labels = audit14.load_labels(labels_path, cases)
    reader = audit14.require_reader_kind(labels_path, "human")
    joined = audit14.join_audit(selected, labels)
    block = audit14.agreement_block(joined)
    block["reader"] = reader
    block["reader_kind"] = "human"
    block["labels_file"] = "evidence/external15/audit/labels.jsonl"
    block["sample"] = (
        "first 50 rows of the frozen paired task list in SHA-256 order of 15101|<trace_id>"
    )
    return block, None


def _utc_z_seconds(value: Any) -> datetime.datetime | None:
    """Parse exactly the fixed-width zero-padded UTC-second shape, never a near miss."""
    if not isinstance(value, str) or UTC_Z_SECONDS_SHAPE.fullmatch(value) is None:
        return None
    try:
        parsed = datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    return parsed.replace(tzinfo=datetime.UTC)


def session_time_endpoints(
    sessions: list[dict[str, Any]],
) -> tuple[datetime.datetime, datetime.datetime] | None:
    """Chronological minimum start and maximum end after validating every timestamp.

    A session with tasks must end strictly after it starts at the one-second evidence
    resolution. An empty resume session may start and end in the same second, but no
    session may end before it starts. Endpoint selection is over parsed datetimes, so
    malformed or noncanonical strings cannot hide behind lexicographic order.
    """
    if not isinstance(sessions, list) or not sessions:
        return None
    starts = []
    ends = []
    for item in sessions:
        ordered = _session_time_order(item)
        if ordered is None:
            return None
        started, ended = ordered
        starts.append(started)
        ends.append(ended)
    return min(starts), max(ends)


def arm_order_reasons(first: dict[str, Any], second: dict[str, Any]) -> list[str]:
    """Artifact-visible failures of the frozen rule that p13 completes before p14 starts.

    The timestamps are self-written by the decode harness, so this is a binding on recorded
    provenance, not independent proof of wall-clock order.
    """
    reasons = []
    first_sessions = first.get("sessions")
    second_sessions = second.get("sessions")
    if not isinstance(first_sessions, list) or not first_sessions:
        reasons.append("p13 has no closed session records")
    if not isinstance(second_sessions, list) or not second_sessions:
        reasons.append("p14 has no closed session records")
    if reasons:
        return reasons
    first_endpoints = session_time_endpoints(first_sessions)
    second_endpoints = session_time_endpoints(second_sessions)
    if first_endpoints is None or second_endpoints is None:
        reasons.append(
            "session start or completion timestamps are malformed, noncanonical, "
            "or internally misordered UTC second timestamps"
        )
    else:
        _first_start, first_end = first_endpoints
        second_start, _second_end = second_endpoints
        if second_start <= first_end:
            reasons.append(
                "p14 first session start is not strictly after the strict p13 artifact's "
                "last recorded completion at one-second resolution"
            )
    try:
        hosts = {
            json.dumps(item["host"], sort_keys=True) for item in [*first_sessions, *second_sessions]
        }
        heads = {
            str(item[key])
            for item in [*first_sessions, *second_sessions]
            for key in ("git_head_start", "git_head_end")
        }
    except (KeyError, TypeError):
        reasons.append("host or git provenance is absent across registered sessions")
        return reasons
    if len(hosts) != 1:
        reasons.append("p13 and p14 registered sessions do not share one host identity")
    if len(heads) != 1:
        reasons.append("p13 and p14 registered sessions do not share one constant git HEAD")
    return reasons


def build(evidence: Path = EVIDENCE) -> dict[str, Any]:
    unmet: list[str] = []
    frame_path = evidence / "eval" / "items.jsonl"
    card: dict[str, Any] = {
        "alpha": ALPHA,
        "bootstrap_resamples": RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "interval_level": round(LEVEL, 6),
        "minimum_detectable_difference_method": (
            "normal approximation at power 0.8 over cluster-level paired differences"
        ),
        "models": {},
        "post_hoc_to": ["1.0.0", "1.1.0", "1.2.0", "1.3.0", "1.4.0"],
        "power_for_detectable_difference": POWER,
        "protocol": PROTOCOL,
        "ratios": {
            ratio_key(ratio): {
                "continuity_label": RATIO_LABELS.get(ratio_key(ratio)),
                "fn_over_fp": float(ratio),
            }
            for ratio in RATIOS
        },
        "sign_flip_flips": SIGN_FLIPS,
        "sign_flip_seed": SIGN_FLIP_SEED,
        "tests": {},
        "tests_in_family": TESTS,
        "unit": (
            "inferred live-id scenario group merged across exact duplicate question texts; "
            "intervals resample whole matched cluster pairs"
        ),
        "unmet": unmet,
    }
    unmet.append(
        "registered H15/H16 protocol-1.5 model-arm evidence: unavailable because the "
        "round-26 decode used generation n_threads=3 with omitted n_threads_batch, "
        "which fell through to 8 batch/prompt-processing threads on the recorded host; "
        "the one allowed decode is consumed and its outputs are demoted to post-hoc "
        "descriptive non-registered evidence"
    )
    if not frame_path.is_file():
        unmet.extend(
            [
                (
                    "fresh v4 frame: evidence/external15/eval/items.jsonl is absent; "
                    "fetch, build and freeze the frame before decode"
                ),
                "model arm ext15_qwen14b_q4_p13: no frozen task list exists before the frame",
                "model arm ext15_qwen14b_q4_p14: no frozen task list exists before the frame",
                "registered human audit: no frozen task list exists before the frame",
            ]
        )
        card["published"] = published(card)
        return card

    rows_all = load_frame("eval", evidence)
    rows = sample(evidence)
    frame = prevalence(rows_all)
    arm_fns = {
        "flag_everything": x.flag_everything,
        "flag_nothing": x.flag_nothing,
        "rules_literal": x.rules_literal,
        "schema_only": x.schema_only,
    }
    arm_preds: dict[str, list[list[Violation]]] | None = None
    comparator_preds: dict[str, list[list[Violation]]] | None = None
    comparator_blocks: dict[str, Any] | None = None
    controls: dict[str, Any] | None = None
    tests: dict[str, Any] = {}
    models: dict[str, Any] = {}
    checkpoints: dict[str, Any] = {}

    def compute_cheap_arms() -> None:
        """Cheap outcomes are computed only once an admissible model artifact exists."""
        nonlocal arm_preds, comparator_preds, comparator_blocks, controls
        if arm_preds is not None:
            return
        arm_preds = {name: predictions(rows, arm) for name, arm in arm_fns.items()}
        comparator_preds = {name: arm_preds[name] for name in COMPARATORS}
        comparator_blocks = {}
        for name, preds in comparator_preds.items():
            comparator_blocks[name] = {
                "balanced_sample": arm_block(rows, preds),
                "prevalence_weighted": {
                    ratio_key(ratio): weighted_mean(weighted_losses(rows, preds, ratio, frame))
                    for ratio in RATIOS
                },
            }
        h16_rows = h16_primary_rows(rows)
        h16_preds = {
            name: aligned_subset(rows, preds, h16_rows) for name, preds in arm_preds.items()
        }
        controls = pair_controls(h16_rows, h16_preds)

    loaded_arms: dict[str, tuple[dict, list[str]]] = {}
    for name in MODEL_ARMS:
        loaded, reasons = load_round26_descriptive_arm(evidence / "eval" / name, name, rows)
        if loaded is None:
            detail = "; ".join(reasons) if reasons else "no finished, pinned completions file"
            unmet.append(f"model arm {name}: {detail}")
            partial = checkpoint_block(evidence / "eval" / name, rows, name)
            if partial is not None:
                checkpoints[name] = partial
            continue
        loaded_arms[name] = loaded

    order_block: dict[str, Any] = {
        "rule": "p14 is ordered only after the strictly bound p13 artifact is complete",
        "status": "not decidable before both model artifacts exist",
        "timestamp_evidence": "self-written decode timestamps; not independent wall-clock proof",
    }
    p13_name = "ext15_qwen14b_q4_p13"
    p14_name = "ext15_qwen14b_q4_p14"
    if p14_name in loaded_arms:
        if p13_name not in loaded_arms:
            order_reasons = ["the strict p13 artifact is not admitted"]
        else:
            order_reasons = arm_order_reasons(loaded_arms[p13_name][0], loaded_arms[p14_name][0])
        if order_reasons:
            unmet.append(
                "model arm ext15_qwen14b_q4_p14: prompt-order binding failed: "
                + "; ".join(order_reasons)
            )
            del loaded_arms[p14_name]
            order_block["status"] = "failed: " + "; ".join(order_reasons)
        else:
            order_block["status"] = (
                "artifact timestamps satisfy the recorded p13-before-p14 order "
                "for the demoted outputs"
            )
    for name, loaded in loaded_arms.items():
        compute_cheap_arms()
        assert comparator_preds is not None
        models[name], model_tests, _preds = model_block(
            name, loaded[0], loaded[1], rows, comparator_preds, frame
        )
        tests.update(model_tests)
    for name in MODEL_ARMS:
        key = f"h16_{name}"
        if key in tests and controls is not None:
            tests[key]["cheap_control_comparison"] = h16_claim(tests[key], controls)
    audit, audit_unmet = read_audit(evidence, rows)
    if audit_unmet:
        unmet.append(audit_unmet)
    h16_rows = h16_primary_rows(rows)
    if task_list_sha256(h16_rows) != H16_PRIMARY_SUBSET_SHA256:
        unmet.append("H16 primary same-item subset does not match its pre-outcome frozen hash")
    decode_tasks_path = evidence / "eval" / "decode_tasks.jsonl"
    decode_tasks_raw = decode_tasks_path.read_bytes() if decode_tasks_path.is_file() else None
    decode_inputs = {
        "fields": ["call", "question", "task_id", "tools"],
        "task_id_content_limitation": (
            "task_id is not prompt content and there are no separate label/generator/item "
            "fields, but every current task_id embeds the source item id and generator "
            "in its identifier string; decode-input blindness is therefore imperfect"
        ),
        "path": "evidence/external15/eval/decode_tasks.jsonl",
        "regenerates_from_scoring_frame": decode_tasks_raw == decode_tasks_bytes(rows),
        "sha256": hashlib.sha256(decode_tasks_raw).hexdigest() if decode_tasks_raw else None,
        "task_id_list_sha256": (
            decode_task_id_sha256(
                strict_json_lines(decode_tasks_raw.decode(), "decode_tasks.jsonl")
            )
            if decode_tasks_raw
            else None
        ),
    }
    if (
        decode_inputs["sha256"] != DECODE_TASKS_SHA256
        or not decode_inputs["regenerates_from_scoring_frame"]
    ):
        unmet.append(
            "labelless decode task list: absent, substituted, or not reproducible "
            "from the frozen frame"
        )
    card.update(
        {
            "arm_order_binding": order_block,
            "audit": audit,
            "checkpoints": checkpoints,
            "cheap_pair_controls": controls,
            "comparators": comparator_blocks,
            "frame": {
                "eval": {
                    **frame_block("eval", rows_all, evidence),
                    "dropped_sha256": frame_hashes(evidence)["dropped"],
                },
                "prevalence": frame,
            },
            "crash_recovery": {
                "rule": "fail_closed_unlogged_rows",
                "status": (
                    "completion rows outside closed session records are never deleted, "
                    "rewritten, estimated or resumed over; they make the checkpoint "
                    "permanently unadmissible. Gracefully closed exact-prefix sessions can resume."
                ),
                "unrecoverable_modes": [
                    "SIGKILL or power loss after row flush but before session close",
                    "partial or corrupt completion/session bytes after power loss",
                ],
            },
            "cost_continuity": {
                "enforce_scale": (
                    "ratio 0.2 loss is fp + 0.2*fn; legacy enforce is 5*fp + fn, "
                    "exactly five times that loss. Continuity is proportional up to the "
                    "positive scale factor 5, not equality in numeric units."
                ),
                "planning_units": (
                    "enforce-like planning numbers inherited in legacy enforce units must "
                    "be divided by 5 before comparison with ratio-0.2 losses; power in "
                    "effect-size units is unchanged because effects scale too."
                ),
                "prevalence_weighting_transport": (
                    "the marginal prevalence weights define the weighted matched-pair "
                    "estimand only; they are not a transport correction to all admitted "
                    "v4 rows and do not correct generator/category/failure-class mix or "
                    "conditioning on clusters with both pass and fail."
                ),
            },
            "decode_inputs": decode_inputs,
            "evidence_status": ROUND26_DEMOTION,
            "execution_binding": {
                "clean_tree_design": (
                    "decode output is written outside the repository and copied into "
                    "evidence only after inference, so session start/end clean-tree flags "
                    "are not made false by the artifact bytes themselves"
                ),
                "loader_requirements": [
                    "llama-cpp-python 0.3.38",
                    "n_gpu_layers 0 CPU-only construction",
                    "generation n_threads and n_threads_batch both exactly 3",
                    "exact completion-row, session-object, host-object and effort-object keys",
                    "effort gpu null and usd 0 for CPU evidence",
                    "exact niceness 10",
                    "one consistent host identity across sessions",
                    "one constant git HEAD across session endpoints",
                    "clean start and end git tree flags",
                ],
                "residual_self_attestation": (
                    "host, git, timestamp and resource fields are written by the decode "
                    "harness; admission binds their consistency but cannot prove an "
                    "operator did not forge them"
                ),
            },
            "label_source": "the BFCL leaderboard checker; not human-validated ground truth",
            "pre_result_deviations": [
                (
                    "limited pre-freeze shape/parser inspection of individual upstream rows "
                    "is recorded in docs/DECISIONS.md on 2026-12-06; protocol 1.5 is not "
                    "a perfectly blind prospective replication"
                ),
                (
                    "post-freeze non-inspection is procedural self-attestation; artifacts "
                    "cannot independently prove what the operator viewed"
                ),
            ],
            "sample": {
                "composition": sample_composition(rows),
                "h16_primary": {
                    "clusters": len({trace["cluster_id"] for _, trace in h16_rows}),
                    "generator_covariance": (
                        "all primary pairs remain different-generator pairs; any licensed "
                        "result is narrow operational checker-status discrimination, not "
                        "unqualified semantic-reading evidence"
                    ),
                    "rule": "same item_id and same question text inside each frozen pair",
                    "subset_sha256": task_list_sha256(h16_rows),
                    "tasks": len(h16_rows),
                },
                "labels": label_counts(rows),
                "selection": "all eligible clusters; generator-counterbalanced greedy pairs",
                "task_list_sha256": task_list_sha256(rows),
                "tasks": len(rows),
            },
            "sources": json.loads((evidence / "SOURCES.json").read_text())["sources"],
            "models": models,
            "tests": tests,
        }
    )
    card["published"] = published(card)
    return card


def published(card: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "interval_level_percent": round(100 * card["interval_level"], 2),
        "model_evidence_status": ROUND26_EVIDENCE_STATUS,
        "registered_protocol_1_5_model_evidence": False,
        "tests": card["tests_in_family"],
    }
    sample = card.get("sample")
    if sample:
        out["sample_tasks"] = sample["tasks"]
        out["sample_clusters"] = sample["composition"]["clusters"]
    frame = card.get("frame", {}).get("prevalence")
    if frame:
        out["frame_failed_rate"] = round(frame["failed_rate"], 4)
        out["frame_failed_rows"] = frame["failed_rows"]
        out["frame_rows"] = frame["rows"]
    return out


def card_bytes(card: dict[str, Any]) -> bytes:
    return (json.dumps(card, indent=2, sort_keys=True) + "\n").encode()


def write(card: dict[str, Any], path: Path = CARD) -> None:
    path.write_bytes(card_bytes(card))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.external15")
    parser.add_argument("command", choices=("card", "check", "write-cases", "write-decode-tasks"))
    args = parser.parse_args(argv)
    if args.command == "write-decode-tasks":
        path = EVIDENCE / "eval" / "decode_tasks.jsonl"
        print(path, write_decode_tasks(path, sample()))
        return
    if args.command == "write-cases":
        rows = sample()
        print(write_cases(EVIDENCE, rows))
        return
    card = build()
    if args.command == "card":
        write(card)
        print(CARD)
        return
    failures = []
    current_bytes = CARD.read_bytes() if CARD.is_file() else None
    if current_bytes != card_bytes(card):
        write(card)
        failures.append("EXTERNAL15_CARD.json did not regenerate byte for byte; rewrote it")
    rows = sample()
    cases_path = EVIDENCE / audit14.AUDIT_DIR / "cases.jsonl"
    expected_cases = audit_cases_bytes(rows)
    current_cases = cases_path.read_bytes() if cases_path.is_file() else None
    if current_cases != expected_cases:
        cases_path.parent.mkdir(parents=True, exist_ok=True)
        cases_path.write_bytes(expected_cases)
        failures.append(
            "evidence/external15/audit/cases.jsonl did not regenerate byte for byte; rewrote it"
        )
    if failures:
        for failure in failures:
            print(failure, file=sys.stderr)
        raise SystemExit(1)
    print("EXTERNAL15_CARD.json regenerates byte for byte")
    print("evidence/external15/audit/cases.jsonl regenerates byte for byte")


if __name__ == "__main__":
    main()
