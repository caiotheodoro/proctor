"""Protocol 1.5 frame, exact-loss, sampling, and pair-control helpers."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from proctor_schema import SEVERITY_WEIGHT, Violation

from proctor_eval.external13 import (
    ALPHA,
    RESAMPLES,
    Row,
    gold_of,
    load_frame,
)
from proctor_eval.external15_spec import (
    BOOTSTRAP_SEED,
    EVIDENCE,
    LEVEL,
    RATIO_KEYS,
    SIGN_FLIP_SEED,
    SIGN_FLIPS,
    TESTS,
)
from proctor_eval.protocol_common import (
    clusters_of as shared_clusters_of,
)
from proctor_eval.protocol_common import (
    comparison_test as shared_comparison_test,
)
from proctor_eval.protocol_common import (
    label_weight_exact,
    rank,
)
from proctor_eval.protocol_common import (
    prevalence as shared_prevalence,
)
from proctor_eval.protocol_common import (
    weighted_losses as shared_weighted_losses,
)
from proctor_eval.strict_json import strict_json_loads


def ratio_key(ratio: Fraction) -> str:
    return RATIO_KEYS[ratio]


def ratio_loss(gold: list[Violation], pred: list[Violation], ratio: Fraction) -> Fraction | float:
    """fp + ratio*fn at the severity-weighted violation level, without rounding."""
    gold_map = {(item.klass, item.call_index): item for item in gold}
    pred_map = {(item.klass, item.call_index): item for item in pred}
    loss: Fraction | float = Fraction(0)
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
    return shared_prevalence(
        rows,
        exact_fraction=True,
        weighting=(
            "a clean task carries 2*(1-p) and a failed task 2*p, where p is the marginal "
            "failed-call share of the whole admitted v4 frame"
        ),
    )


def label_weight(label: str, frame: dict[str, Any]) -> Fraction:
    return label_weight_exact(label, frame)


def weighted_losses(
    rows: list[Row], preds: list[list[Violation]], ratio: Fraction, frame: dict[str, Any]
) -> list[float]:
    return shared_weighted_losses(
        rows,
        preds,
        lambda trace, pred: ratio_loss(gold_of(trace), pred, ratio),
        frame,
        label_weight,
    )


def clusters_of(rows: list[Row]) -> list[str]:
    return shared_clusters_of(rows, "cluster_id")


def _rank(seed: int, key: str) -> str:
    return rank(seed, key)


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
    model: list[float],
    comparator: list[float],
    clusters: list[str],
    comparator_name: str,
    *,
    resamples: int = RESAMPLES,
) -> dict[str, Any]:
    return shared_comparison_test(
        model,
        comparator,
        clusters,
        comparator_name,
        level=LEVEL,
        correction=ALPHA / TESTS,
        resamples=resamples,
        bootstrap_seed=BOOTSTRAP_SEED,
        sign_flips=SIGN_FLIPS,
        sign_flip_seed=SIGN_FLIP_SEED,
    )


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
