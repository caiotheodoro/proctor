"""Post hoc diagnostics. Nothing here is a pre-registered arm, hypothesis, or interval.

The frozen protocol says no arm is added after freeze, so every figure this module produces
is written under `results.post_hoc` and is named post hoc wherever it is quoted
(docs/DECISIONS.md, 2026-12-01). The pre-registered blocks are not touched.

Means are exact: a loss is an integer-valued float, so each mean is `total / n`.
"""

from __future__ import annotations

import json
import random
import statistics
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from typing import Any

from proctor_forge import generate, generate_seeded
from proctor_schema import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CELLS,
    COST_PROFILES,
    SCHEMAS,
    SPLITS,
    Task,
    Trace,
    Violation,
)
from proctor_schema_check import schema_only

from proctor_eval.score import _quantile, flag_everything, task_loss

PROFILES = ("audit", "enforce")
FRESH_DATA_SEEDS = (2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008)
Rows = list[tuple[Task, Trace]]
Arm = Callable[[Task, Trace], list[Violation]]


def flag_nothing(task: Task, trace: Trace) -> list[Violation]:
    """The empty prediction. It is also what an unparseable completion is scored as."""
    return []


def oracle_ceiling(task: Task, trace: Trace) -> list[Violation]:
    """Returns the gold set. A ceiling, not a detector: its loss is 0 by construction."""
    return list(task.violations)


def cell_of(task: Task) -> str:
    return task.task_id.split("-")[1]


def _shape(tool: str, payload: dict[str, Any]) -> tuple:
    """Keys and value types. A value stays only where the catalog schema declares an enum."""
    props = SCHEMAS.get(tool, {}).get("properties", {})
    out = []
    for key in sorted(payload):
        value = payload[key]
        if "enum" in props.get(key, {}) and isinstance(value, str):
            out.append((key, value))
        else:
            out.append((key, type(value).__name__))
    return tuple(out)


def skeleton(task: Task, trace: Trace) -> str:
    """The structure of a row with every drawn number and free string masked.

    It reads the request intent, the tool descriptions, and for each call the tool name and
    the shape of its arguments and result. It does not read the gold set, the fixture, or any
    oracle rule, so two rows that differ only in a drawn value share a skeleton.
    """
    payload = {
        "calls": [
            [call.tool, _shape(call.tool, call.args), _shape("", call.result)]
            for call in trace.calls
        ],
        "descriptions": [[tool.name, tool.description] for tool in task.tools],
        "intent": task.request["intent"],
    }
    return json.dumps(payload, sort_keys=True)


def _label(violations: list[Violation]) -> tuple:
    return tuple((item.klass, item.severity, item.call_index) for item in violations)


def fit_train_lookup(train_rows: Rows) -> dict[str, tuple]:
    """Skeleton to the most common training gold set. Ties go to the smaller label."""
    votes: dict[str, Counter] = {}
    for task, trace in train_rows:
        votes.setdefault(skeleton(task, trace), Counter())[_label(task.violations)] += 1
    table = {}
    for key, counter in votes.items():
        top = max(counter.values())
        table[key] = min(
            (label for label, count in counter.items() if count == top),
            key=lambda label: [(k, s, -1 if i is None else i) for k, s, i in label],
        )
    return table


def train_lookup_arm(table: dict[str, tuple]) -> Arm:
    """A lookup table fit on `train` gold labels. An unseen skeleton predicts nothing."""

    def predict(task: Task, trace: Trace) -> list[Violation]:
        return [
            Violation.model_validate({"class": klass, "severity": severity, "call_index": index})
            for klass, severity, index in table.get(skeleton(task, trace), ())
        ]

    return predict


def losses(rows: Rows, arm: Arm, profile: str) -> list[float]:
    return [task_loss(task.violations, arm(task, trace), profile) for task, trace in rows]


def _exact(values: list[float]) -> Fraction:
    total = Fraction(0)
    for value in values:
        total += Fraction(value)
    return total


def _mean_block(values: list[float]) -> dict[str, Any]:
    total = _exact(values)
    if total.denominator != 1:
        raise ValueError("a task loss stopped being an integer; exact totals no longer apply")
    return {"mean": round(float(total / len(values)), 6), "n": len(values), "total": int(total)}


def per_cell_losses(rows: Rows, arm: Arm, profile: str) -> dict[str, list[float]]:
    """The distinct per-task losses inside each cell, sorted."""
    seen: dict[str, set[float]] = {cell: set() for cell in CELLS}
    for (task, _), loss in zip(rows, losses(rows, arm, profile), strict=True):
        seen[cell_of(task)].add(loss)
    return {cell: sorted(values) for cell, values in seen.items()}


def miss_and_false_alarm_weight(audit_total: Fraction, enforce_total: Fraction) -> tuple:
    """Split an arm's two profile totals into missed weight and false-alarm weight.

    Loss is `fn * missed + fp * false_alarm` and the two frozen profiles give two equations.
    """
    a = COST_PROFILES["audit"]
    e = COST_PROFILES["enforce"]
    a_fn, a_fp, e_fn, e_fp = (Fraction(x) for x in (a["fn"], a["fp"], e["fn"], e["fp"]))
    det = a_fn * e_fp - a_fp * e_fn
    missed = (audit_total * e_fp - a_fp * enforce_total) / det
    false_alarm = (a_fn * enforce_total - audit_total * e_fn) / det
    return missed, false_alarm


def stratified_paired_diff(
    left: list[float],
    right: list[float],
    strata: list[str],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Percentile interval for mean(left) - mean(right), resampling inside each stratum.

    The design fixes how many tasks each cell holds, so the cell mix is not resampled.
    """
    groups: dict[str, list[float]] = {}
    for a, b, key in zip(left, right, strata, strict=True):
        groups.setdefault(key, []).append(a - b)
    rng = random.Random(seed)
    n = len(left)
    diffs = []
    for _ in range(resamples):
        total = 0.0
        for key in sorted(groups):
            values = groups[key]
            for _ in values:
                total += values[rng.randrange(len(values))]
        diffs.append(total / n)
    diffs.sort()
    return {
        "diff": sum(left) / n - sum(right) / n,
        "hi": _quantile(diffs, 0.975),
        "lo": _quantile(diffs, 0.025),
    }


def within_cell_sd(left: list[float], right: list[float], strata: list[str]) -> dict[str, float]:
    groups: dict[str, list[float]] = {}
    for a, b, key in zip(left, right, strata, strict=True):
        groups.setdefault(key, []).append(a - b)
    return {key: round(statistics.pstdev(values), 6) for key, values in sorted(groups.items())}


def fresh_seed_means(seeds: tuple[int, ...] = FRESH_DATA_SEEDS) -> dict[str, Any]:
    """Model-free arm means on fresh data seeds, same cell counts as `test`.

    The frozen splits are not read here and none of these rows is a reported population.
    The question is only whether a new draw of the generator moves an arm's mean at all.
    """
    frozen = {spec["seed"] for spec in SPLITS.values()}
    if frozen & set(seeds):
        raise ValueError("a fresh data seed collides with a frozen split seed")
    per_cell = SPLITS["test"]["per_cell"]
    arms: dict[str, Arm] = {
        "flag_everything": flag_everything,
        "flag_nothing": flag_nothing,
        "schema_only": schema_only,
    }
    means: dict[str, dict[str, list[float]]] = {
        name: {profile: [] for profile in PROFILES} for name in arms
    }
    for seed in seeds:
        rows = generate_seeded(f"fresh{seed}", seed, per_cell)
        for name, arm in arms.items():
            for profile in PROFILES:
                means[name][profile].append(_mean_block(losses(rows, arm, profile))["mean"])
    spread = {
        name: {profile: round(statistics.pstdev(values), 6) for profile, values in block.items()}
        for name, block in means.items()
    }
    return {
        "across_seed_sd": spread,
        "max_across_seed_sd": max(sd for block in spread.values() for sd in block.values()),
        "means": {
            name: {profile: sorted(set(values)) for profile, values in block.items()}
            for name, block in means.items()
        },
        "per_cell": per_cell,
        "seeds": list(seeds),
    }


def score_post_hoc(rows: Rows | None = None) -> dict[str, Any]:
    """Every model-free post hoc figure, from the frozen `test` and `train` splits."""
    rows = rows if rows is not None else generate("test")
    train_rows = generate("train")
    table = fit_train_lookup(train_rows)
    arms: dict[str, Arm] = {
        "flag_everything": flag_everything,
        "flag_nothing": flag_nothing,
        "oracle": oracle_ceiling,
        "schema_only": schema_only,
        "train_lookup": train_lookup_arm(table),
    }
    scored = {
        name: {profile: losses(rows, arm, profile) for profile in PROFILES}
        for name, arm in arms.items()
    }
    strata = [cell_of(task) for task, _ in rows]
    arm_blocks = {
        name: {profile: _mean_block(values) for profile, values in block.items()}
        for name, block in scored.items()
    }
    cells = {
        name: {profile: per_cell_losses(rows, arm, profile) for profile in PROFILES}
        for name, arm in arms.items()
    }

    constants = ("flag_everything", "flag_nothing")
    best_constant = {
        profile: min(constants, key=lambda name: arm_blocks[name][profile]["total"])
        for profile in PROFILES
    }
    weights = {
        name: miss_and_false_alarm_weight(
            Fraction(arm_blocks[name]["audit"]["total"]),
            Fraction(arm_blocks[name]["enforce"]["total"]),
        )
        for name in constants
    }
    extra_false_alarm = weights["flag_everything"][1] - weights["flag_nothing"][1]
    recovered = weights["flag_nothing"][0] - weights["flag_everything"][0]
    crossover = extra_false_alarm / recovered
    frozen_ratio = {
        profile: COST_PROFILES[profile]["fn"] / COST_PROFILES[profile]["fp"] for profile in PROFILES
    }

    schema_vs_nothing = {}
    for profile in PROFILES:
        left, right = scored["schema_only"][profile], scored["flag_nothing"][profile]
        interval = stratified_paired_diff(left, right, strata)
        schema_vs_nothing[profile] = {
            "diff": round(interval["diff"], 6),
            "max_within_cell_sd": max(within_cell_sd(left, right, strata).values()),
            "total": int(_exact(left) - _exact(right)),
        }

    h1_left, h1_right = scored["schema_only"]["enforce"], scored["flag_everything"]["enforce"]
    h1_strat = stratified_paired_diff(h1_left, h1_right, strata)
    h1_sd = within_cell_sd(h1_left, h1_right, strata)

    train_skeletons = set(table)
    test_skeletons = {skeleton(task, trace) for task, trace in rows}
    fresh = fresh_seed_means()

    out = {
        "arms": arm_blocks,
        "best_constant": best_constant,
        "constant_arm_crossover": {
            "flag_everything_false_alarm_weight": int(weights["flag_everything"][1]),
            "flag_everything_missed_weight": int(weights["flag_everything"][0]),
            "flag_nothing_missed_weight": int(weights["flag_nothing"][0]),
            "fn_over_fp": round(float(crossover), 6),
            "frozen_fn_over_fp": frozen_ratio,
        },
        "fresh_data_seeds": fresh,
        "h1_stratified": {
            "cells_with_zero_sd": sum(1 for sd in h1_sd.values() if sd == 0),
            "diff": round(h1_strat["diff"], 6),
            "hi": round(h1_strat["hi"], 6),
            "lo": round(h1_strat["lo"], 6),
            "within_cell_sd": h1_sd,
        },
        "note": (
            "Post hoc. None of this was pre-registered; no arm here is a protocol arm. "
            "See docs/DECISIONS.md, 2026-12-01."
        ),
        "per_cell_losses": cells,
        "schema_only_minus_flag_nothing": schema_vs_nothing,
        "skeletons": {
            "test": len(test_skeletons),
            "test_seen_in_train": len(test_skeletons & train_skeletons),
            "train": len(train_skeletons),
        },
    }
    out["published"] = {
        "crossover_fn_over_fp": round(float(crossover), 2),
        "flag_nothing_audit": round(arm_blocks["flag_nothing"]["audit"]["mean"], 2),
        "flag_nothing_enforce": round(arm_blocks["flag_nothing"]["enforce"]["mean"], 2),
        "fresh_seed_count": len(fresh["seeds"]),
        "fresh_seed_max_sd": fresh["max_across_seed_sd"],
        "h1_stratified_hi": round(h1_strat["hi"], 2),
        "h1_stratified_lo": round(h1_strat["lo"], 2),
        "oracle_audit": round(arm_blocks["oracle"]["audit"]["mean"], 2),
        "oracle_enforce": round(arm_blocks["oracle"]["enforce"]["mean"], 2),
        "schema_minus_nothing_audit": round(schema_vs_nothing["audit"]["diff"], 2),
        "schema_minus_nothing_enforce": round(schema_vs_nothing["enforce"]["diff"], 2),
        "skeletons_test": len(test_skeletons),
        "skeletons_test_seen_in_train": len(test_skeletons & train_skeletons),
        "train_lookup_audit": round(arm_blocks["train_lookup"]["audit"]["mean"], 2),
        "train_lookup_enforce": round(arm_blocks["train_lookup"]["enforce"]["mean"], 2),
    }
    return out


def model_arms_vs_flag_nothing(results: dict[str, Any]) -> dict[str, Any] | None:
    """Whether the scored model arms are numerically the empty prediction.

    Reads the pre-registered `judge` and `h4` blocks and compares them with `flag_nothing`.
    Returns None when neither block exists. It cannot tell an unparseable completion from a
    parsed empty list; the judge block's `parse_misses` is the only record of that.
    """
    post = results.get("post_hoc")
    if post is None or ("judge" not in results and "h4" not in results):
        return None
    nothing = post["arms"]["flag_nothing"]
    out: dict[str, Any] = {}
    if "judge" in results:
        judge = results["judge"]
        out["judge_equals_flag_nothing"] = all(
            judge[profile]["mean"] == nothing[profile]["mean"] for profile in PROFILES
        )
        out["judge_parsed_completions"] = judge["n"] - judge["parse_misses"]
    if "h4" in results:
        seed_losses = results["h4"]["losses"]
        out["trained_seeds_equal_to_flag_nothing"] = sum(
            1 for loss in seed_losses if loss == nothing["enforce"]["mean"]
        )
        out["trained_seeds"] = len(seed_losses)
    return out
