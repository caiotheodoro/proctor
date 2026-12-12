"""Deterministic post hoc dependence and label-noise sensitivity for external evidence."""

from __future__ import annotations

import argparse
import hashlib
import math
import statistics
import sys
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

from proctor_schema import Violation

from proctor_eval import external13 as x13
from proctor_eval import external14 as x14
from proctor_eval import external15 as x15
from proctor_eval.evidence import strict_json_file
from proctor_eval.external13 import Row
from proctor_eval.external14_admission import parse_completion_14
from proctor_eval.external15_admission import parse_completion_15
from proctor_eval.external15_spec import RATIO_KEYS
from proctor_eval.protocol_common import card_bytes, compare_only, write_bytes
from proctor_eval.robust import t_interval
from proctor_eval.score import ROOT, task_loss

ARTIFACT = ROOT / "EXTERNAL_ROBUSTNESS.json"
MIN_INFORMATIVE_CLUSTERS = 30
CORRECTED_ALPHA_13 = x13.ALPHA / x13.TESTS
CORRECTED_ALPHA_14 = x14.ALPHA / x14.TESTS
CORRECTED_ALPHA_15 = x15.ALPHA / x15.TESTS
GOLD_LABELS = ("clean", "wrong_tool", "schema_break", "arg_mismatch")
# fmt: off
FIXED_CHEAP_ARMS = (
    "flag_everything", "flag_nothing", "rules_literal", "rules_overlap", "schema_only")
NOISE_CAP_FRACTIONS = (0.01, 0.05, 0.10)
CARD_NAMES = ("EXTERNAL13_CARD.json", "EXTERNAL14_CARD.json", "EXTERNAL15_CARD.json")
LEGACY_COST_KEYS = (
    "clusters", "diff", "hi", "lo", "outcome", "sign_flip_p", "verdict",
    "descriptive_verdict", "evidence_status")
# fmt: on


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_sign_fraction(positive: int, negative: int) -> Fraction:
    """Legacy two-sided sign-test probability as an exact fraction; ties are dropped."""
    n = positive + negative
    if n == 0:
        return Fraction(1)
    k = max(positive, negative)
    tail = sum((Fraction(math.comb(n, i), 2**n) for i in range(k, n + 1)), Fraction(0))
    return min(Fraction(1), 2 * tail)


def fraction_pair(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


def rounded(value: float, places: int = 9) -> float:
    return round(float(value), places)


def read_card(name: str) -> dict[str, Any]:
    return strict_json_file(ROOT / name, name)


def gold_of_label(label: str) -> list[Violation]:
    return [] if label == "clean" else [x13._v(label)]


def mean_sign(values: list[float]) -> str:
    mean = statistics.fmean(values)
    return "positive" if mean > 0 else "negative" if mean < 0 else "zero"


def cluster_design(rows: list[tuple[str, float]]) -> dict[str, Any]:
    """Collapse rows first; cluster counts are upper bounds, not proof of independence."""
    grouped: dict[str, list[float]] = {}
    for key, value in rows:
        grouped.setdefault(key, []).append(value)
    sizes = [len(values) for _, values in sorted(grouped.items())]
    means = [statistics.fmean(values) for _, values in sorted(grouped.items())]
    n = sum(sizes)
    positive = sum(1 for value in means if value > 0)
    negative = sum(1 for value in means if value < 0)
    ties = len(means) - positive - negative
    exact = exact_sign_fraction(positive, negative)
    row_mean = statistics.fmean(value for _, value in rows) if rows else 0.0
    cluster_mean = statistics.fmean(means) if means else 0.0
    interval: dict[str, Any]
    if len(means) < 2:
        interval = {"status": "uninformative: fewer than two collapsed clusters"}
    elif statistics.stdev(means) == 0:
        interval = {
            "df": len(means) - 1,
            "hi": rounded(cluster_mean, 9),
            "lo": rounded(cluster_mean, 9),
            "mean_of_cluster_means": rounded(cluster_mean, 9),
            "outcome": "below" if cluster_mean < 0 else "above" if cluster_mean > 0 else "zero",
            "status": "zero variance across collapsed cluster means",
        }
    else:
        got = t_interval(means, 0.95)
        got["status"] = "student-t descriptive interval over equally weighted cluster means"
        interval = got
    design = 1.0 if n == 0 else n * sum(size * size for size in sizes) / (n * n)
    mean_size = rounded(n / len(sizes), 9) if sizes else 0.0
    # fmt: off
    return {
        "cluster_mean_of_means": rounded(cluster_mean), "cluster_size_max": max(sizes, default=0),
        "cluster_size_mean": mean_size, "cluster_size_min": min(sizes, default=0),
        "collapse_design_effect_rows_per_effective_cluster": mean_size,
        "collapse_first_t_interval_95": interval,
        "effective_independent_clusters_upper_bound": len(sizes),
        "effective_cluster_status": (
            "at_least_30_nonempty_collapsed_clusters" if len(sizes) >= MIN_INFORMATIVE_CLUSTERS
            else "uninformative_too_few_nonempty_collapsed_clusters"),
        "exact_sign_test_on_cluster_means": {
            "negative": negative, "p_fraction": fraction_pair(exact),
            "p_unrounded": float(exact), "positive": positive, "ties": ties},
        "mean_sign": mean_sign(means) if means else "zero", "rows": n,
        "row_weighted_mean_difference": rounded(row_mean),
        "unequal_cluster_size_design_effect": rounded(design)}
    # fmt: on


def group_rows(rows: list[Row], diffs: list[float], mode: str) -> list[tuple[str, float]]:
    out = []
    for (item, trace), diff in zip(rows, diffs, strict=True):
        scenario = item.get("scenario_key") or item["category"]
        if mode == "registered_unit":
            key = trace.get("cluster_id", trace["item_id"])
        elif mode == "exact_text":
            key = item["question"]
        elif mode == "scenario_exact_text":
            key = scenario + "\x1f" + item["question"]
        elif mode == "scenario":
            key = scenario
        elif mode == "generator":
            key = trace["generator"]
        else:
            raise ValueError(f"unknown grouping mode {mode}")
        out.append((key, diff))
    return out


def collapse_summary(rows: list[Row], diffs: list[float]) -> dict[str, Any]:
    modes = ("registered_unit", "exact_text", "scenario_exact_text", "scenario", "generator")
    return {mode: cluster_design(group_rows(rows, diffs, mode)) for mode in modes}


def loss_for(
    protocol: str,
    pred: list[Violation],
    gold_label: str,
    profile_or_ratio: str | Fraction,
    frame: dict[str, Any] | None,
) -> float:
    gold = gold_of_label(gold_label)
    if protocol in {"1.3", "1.4"}:
        value = task_loss(gold, pred, str(profile_or_ratio))
        if protocol == "1.4":
            assert frame is not None
            value *= x14.label_weight(gold_label, frame)
        return float(value)
    assert frame is not None
    assert isinstance(profile_or_ratio, Fraction)
    ratio_value = x15.ratio_loss(gold, pred, profile_or_ratio)
    return float(ratio_value * x15.label_weight(gold_label, frame))


def noise_bounds(
    protocol: str,
    rows: list[Row],
    model_preds: list[list[Violation]],
    comparator_preds: list[list[Violation]],
    profile_or_ratio: str | Fraction,
    observed_diffs: list[float],
    frame: dict[str, Any] | None,
) -> dict[str, Any]:
    """Deterministic partial-identification bounds under capped row relabelling."""
    negative_moves: list[float] = []
    positive_moves: list[float] = []
    observed = statistics.fmean(observed_diffs)
    for (_, _trace), model_pred, comparator_pred, observed_diff in zip(
        rows, model_preds, comparator_preds, observed_diffs, strict=True
    ):
        alternatives = []
        for label in GOLD_LABELS:
            model_loss = loss_for(protocol, model_pred, label, profile_or_ratio, frame)
            comparator_loss = loss_for(protocol, comparator_pred, label, profile_or_ratio, frame)
            alternatives.append(model_loss - comparator_loss)
        low = min(alternatives) - observed_diff
        high = max(alternatives) - observed_diff
        negative_moves.append(low)
        positive_moves.append(high)
    negative_moves.sort()
    positive_moves.sort(reverse=True)
    n = len(rows)
    caps = sorted({1, 2, *(math.ceil(n * share) for share in NOISE_CAP_FRACTIONS), n})

    def interval_at(cap: int) -> tuple[float, float]:
        lower_shift = sum(negative_moves[:cap]) / n
        upper_shift = sum(positive_moves[:cap]) / n
        return observed + lower_shift, observed + upper_shift

    cap_rows = []
    breaking = None
    for cap in caps:
        lo, hi = interval_at(cap)
        cap_rows.append(
            {
                "cap_row_reclassifications": cap,
                "cap_share_of_rows": rounded(cap / n, 9),
                "includes_zero": lo <= 0 <= hi,
                "lower_row_mean_difference": rounded(lo),
                "upper_row_mean_difference": rounded(hi),
            }
        )
    for cap in range(n + 1):
        lo, hi = interval_at(cap)
        if lo <= 0 <= hi:
            breaking = cap
            break
    lo, hi = interval_at(n)
    # fmt: off
    return {
        "assumptions": {
            "gold_state_space": list(GOLD_LABELS),
            "noise_process": "deterministic row-gold caps; no estimated misclassification rate",
            "sensitivity": "not estimated or assumed; deterministic caps only",
            "specificity": "not estimated or assumed; deterministic caps only",
            "prevalence_weighting": "prevalence weights frozen; corrected prevalence unidentified"},
        "breaking_point": {
            "criterion": "first row-reclassification cap whose interval includes zero",
            "row_reclassifications": breaking,
            "share_of_rows": rounded(breaking / n, 9) if breaking is not None else None},
        "cap_intervals": cap_rows,
        "non_identifiability": "no independent human truth/noise distribution; bounds only",
        "observed_row_mean_difference": rounded(observed),
        "unbounded_deterministic_interval": {
            "includes_zero": lo <= 0 <= hi, "lower_row_mean_difference": rounded(lo),
            "upper_row_mean_difference": rounded(hi)}}
    # fmt: on


def sign_of(value: float) -> str:
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


def correction_alpha_for(protocol: str) -> float:
    return {"1.3": CORRECTED_ALPHA_13, "1.4": CORRECTED_ALPHA_14, "1.5": CORRECTED_ALPHA_15}[
        protocol
    ]


def cost_conclusion(
    collapse: dict[str, Any], noise: dict[str, Any], legacy: dict[str, Any], correction_alpha: float
) -> dict[str, Any]:
    exact_text = collapse["exact_text"]
    legacy_outcome = legacy.get("outcome")
    if legacy_outcome == "includes_zero":
        verdict = "uninformative"
        reason = "the frozen result includes zero; non-separation is not evidence of no difference"
    elif exact_text["effective_independent_clusters_upper_bound"] < MIN_INFORMATIVE_CLUSTERS:
        verdict = "uninformative"
        reason = "fewer than 30 exact-text collapsed clusters"
    else:
        means = {name: block["mean_sign"] for name, block in collapse.items()}
        stable_direction = len(set(means.values())) == 1
        sign_test = exact_text["exact_sign_test_on_cluster_means"]
        exact_text_outcome = "includes_zero"
        if sign_test["p_unrounded"] < correction_alpha:
            exact_text_outcome = "above" if exact_text["cluster_mean_of_means"] > 0 else "below"
        noise_stable = False
        for cap in noise["cap_intervals"]:
            if cap["cap_share_of_rows"] >= 0.05:
                noise_stable = not cap["includes_zero"]
                break
        if stable_direction and noise_stable and exact_text_outcome == legacy_outcome:
            verdict = "robust"
            reason = "collapse direction/sign outcome and five-percent noise interval preserve it"
        else:
            verdict = "fragile"
            reason = "collapse direction/sign outcome or five-percent noise interval fails"
    return {
        "conclusion": verdict,
        "interpretation": "post hoc sensitivity only; not a correction or truth",
        "legacy_outcome": legacy_outcome,
        "legacy_verdict": legacy.get("verdict", legacy.get("descriptive_verdict")),
        "reason": reason,
    }


def cost_entry(
    protocol: str,
    test_name: str,
    rows: list[Row],
    model_preds: list[list[Violation]],
    comparator_preds: list[list[Violation]],
    model_losses: list[float],
    comparator_losses: list[float],
    profile_or_ratio: str | Fraction,
    frame: dict[str, Any] | None,
    legacy: dict[str, Any],
    model_label: str,
    comparator_label: str,
    estimand_label: str,
) -> dict[str, Any]:
    diffs = [a - b for a, b in zip(model_losses, comparator_losses, strict=True)]
    collapse = collapse_summary(rows, diffs)
    noise = noise_bounds(
        protocol, rows, model_preds, comparator_preds, profile_or_ratio, diffs, frame
    )
    row_mean = statistics.fmean(diffs)
    return {
        "checker_label_noise": noise,
        "collapse_first_sensitivity": collapse,
        "comparator": comparator_label,
        "conclusion": cost_conclusion(collapse, noise, legacy, correction_alpha_for(protocol)),
        "estimand": estimand_label,
        "legacy": {key: legacy[key] for key in LEGACY_COST_KEYS if key in legacy},
        "model_or_arm": model_label,
        "registered_unit_recomputed": {
            "matches_legacy_diff_within_1e-6": abs(row_mean - float(legacy.get("diff", row_mean)))
            <= 1e-6,
            "row_weighted_mean_difference": rounded(row_mean),
        },
        "rows": len(rows),
        "test": test_name,
    }


def load_model_preds13(rows: list[Row]) -> dict[str, list[list[Violation]]]:
    out = {}
    for name in x13.MODEL_ARMS:
        loaded = x13.load_arm(x13.EVIDENCE / "eval" / name, name, rows)
        if loaded is None:
            raise ValueError(f"frozen protocol 1.3 arm is not admitted: {name}")
        out[name] = [pred for pred, _ in (x13.parse_completion_13(raw) for raw in loaded[1])]
    return out


def load_model_preds14(rows: list[Row]) -> dict[str, list[list[Violation]]]:
    out = {}
    for name in x14.MODEL_ARMS:
        loaded = x14.load_arm(x14.EVIDENCE / "eval" / name, name, rows)
        if loaded is None:
            raise ValueError(f"frozen protocol 1.4 arm is not admitted: {name}")
        out[name] = [pred for pred, _ in (parse_completion_14(name, raw) for raw in loaded[1])]
    return out


def load_model_preds15(rows: list[Row]) -> dict[str, list[list[Violation]]]:
    out = {}
    for name in x15.MODEL_ARMS:
        loaded, reasons = x15.load_round26_descriptive_arm(x15.EVIDENCE / "eval" / name, name, rows)
        if loaded is None:
            raise ValueError(f"frozen protocol 1.5 descriptive arm is not admitted: {reasons}")
        out[name] = [pred for pred, _ in (parse_completion_15(name, raw) for raw in loaded[1])]
    return out


# fmt: off
def build_cost_entries() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    card13, card14, card15 = map(read_card, CARD_NAMES)
    entries: dict[str, Any] = {}
    prediction_context: dict[str, dict[str, Any]] = {}
    dev_rows = x13.load_frame("dev")
    eval_rows13 = x13.load_frame("eval")
    dev_sample13 = x13.matched_sample(dev_rows, x13.DEV_SAMPLE_SEED, None)
    rows13 = x13.matched_sample(eval_rows13, x13.EVAL_SAMPLE_SEED, x13.EVAL_ITEMS)
    arms13 = x13.cheap_arms(dev_rows, dev_sample13)
    full_cheap13 = {name: x13.predictions(eval_rows13, arm) for name, arm in arms13.items()}
    cheap13 = {name: x13.predictions(rows13, arm) for name, arm in arms13.items()}
    losses13 = x13.losses
    model_preds13 = load_model_preds13(rows13)
    prediction_context["1.3"] = {"cheap": cheap13, "models": model_preds13, "rows": rows13}
    for profile in x13.PROFILES:
        test_name = f"h10_{profile}"
        legacy = card13["tests"][test_name]
        arm = legacy["arm"]
        model_losses = x13.losses(eval_rows13, full_cheap13[arm], profile)
        entries[f"1.3/{test_name}"] = cost_entry(
            "1.3", test_name, eval_rows13, full_cheap13[arm], [[] for _ in eval_rows13],
            model_losses, [0.0] * len(eval_rows13), profile, None, legacy, arm,
            "zero_loss_reference", f"cost profile {profile}; cheap arm against zero")
    for model, preds in sorted(model_preds13.items()):
        for profile in x13.PROFILES:
            test_name = f"h11_{model}_{profile}"
            legacy = card13["tests"][test_name]
            comparator = legacy["comparator"]
            entries[f"1.3/{test_name}"] = cost_entry(
                "1.3", test_name, rows13, preds, cheap13[comparator],
                losses13(rows13, preds, profile), losses13(rows13, cheap13[comparator], profile),
                profile, None, legacy, model, comparator,
                f"cost profile {profile}; model minus comparator")

    rows14 = x14.sample()
    eval_frame14 = x14.prevalence(x13.load_frame("eval"))
    weighted14 = x14.weighted_losses
    model_preds14 = load_model_preds14(rows14)
    cheap14 = {
        "flag_nothing": x13.predictions(rows14, x13.flag_nothing),
        "schema_only": x13.predictions(rows14, x13.schema_only)}
    prediction_context["1.4"] = {"cheap": cheap14, "models": model_preds14, "rows": rows14}
    for model, preds in sorted(model_preds14.items()):
        for profile in x13.PROFILES:
            model_losses = weighted14(rows14, preds, profile, eval_frame14)
            for comparator in x14.COMPARATORS:
                test_name = f"h13_{model}_{profile}_{comparator}"
                legacy = card14["tests"][test_name]
                comparator_losses = weighted14(rows14, cheap14[comparator], profile, eval_frame14)
                entries[f"1.4/{test_name}"] = cost_entry(
                    "1.4", test_name, rows14, preds, cheap14[comparator], model_losses,
                    comparator_losses, profile, eval_frame14, legacy, model, comparator,
                    f"prevalence-weighted cost profile {profile}; model minus comparator")

    rows15 = x15.sample()
    frame15 = x15.prevalence(x15.load_frame("eval", x15.EVIDENCE))
    model_preds15 = load_model_preds15(rows15)
    cheap15 = {
        "flag_nothing": x13.predictions(rows15, x13.flag_nothing),
        "schema_only": x13.predictions(rows15, x13.schema_only)}
    prediction_context["1.5"] = {"cheap": cheap15, "models": model_preds15, "rows": rows15}
    for model, preds in sorted(model_preds15.items()):
        for ratio in x15.RATIOS:
            ratio_name = RATIO_KEYS[ratio]
            model_losses = x15.weighted_losses(rows15, preds, ratio, frame15)
            for comparator in x15.COMPARATORS:
                test_name = f"h15_{model}_{ratio_name}_{comparator}"
                legacy = card15["tests"][test_name]
                comparator_losses = x15.weighted_losses(rows15, cheap15[comparator], ratio, frame15)
                entries[f"1.5/{test_name}"] = cost_entry(
                    "1.5", test_name, rows15, preds, cheap15[comparator], model_losses,
                    comparator_losses, ratio, frame15, legacy, model, comparator,
                    f"prevalence-weighted fn/fp ratio {ratio_name}; model minus comparator")
    return entries, prediction_context
# fmt: on


def scalar_leaf_count(value: Any) -> int:
    if isinstance(value, dict):
        return sum(scalar_leaf_count(entry) for entry in value.values())
    if isinstance(value, list | tuple):
        return sum(scalar_leaf_count(entry) for entry in value)
    return 1


def pair_groups(rows: list[Row]) -> dict[str, list[Row]]:
    groups: dict[str, list[Row]] = {}
    for row in rows:
        key = row[1].get("cluster_id", row[1]["item_id"])
        groups.setdefault(key, []).append(row)
    return {key: group for key, group in groups.items() if len(group) == 2}


def outcome_counts(
    groups: dict[str, list[Row]], flags: dict[str, bool], *, include_noise: bool = True
) -> dict[str, Any]:
    plus = minus = ties = 0
    for group in groups.values():
        states = {row[1]["label"] != "clean": flags[row[1]["trace_id"]] for row in group}
        if states.get(True) and not states.get(False):
            plus += 1
        elif states.get(False) and not states.get(True):
            minus += 1
        else:
            ties += 1
    exact = exact_sign_fraction(plus, minus)
    pairs = len(groups)
    net = plus - minus
    cap_values = sorted(
        {1, 2, math.ceil(max(pairs, 1) * 0.01), math.ceil(max(pairs, 1) * 0.05), pairs}
    )
    breaking = None
    for cap in range(pairs + 1):
        if net - 2 * cap <= 0 <= net + 2 * cap:
            breaking = cap
            break
    # fmt: off
    out: dict[str, Any] = {
        "discordant_difference": rounded(net / pairs, 9) if pairs else None,
        "exact_sign_test": {"p_fraction": fraction_pair(exact), "p_unrounded": float(exact)},
        "failed_only_flagged": plus, "pairs": pairs,
        "passed_only_flagged": minus, "ties": ties}
    # fmt: on
    if include_noise:
        out["noise_partial_identification"] = {
            "assumption": "caps count changed pair orientations; no noise-process assumption",
            "breaking_point": {
                "pair_outcome_reclassifications": breaking,
                "share_of_pairs": (
                    rounded(breaking / pairs, 9) if breaking is not None and pairs else None
                ),
            },
            "cap_intervals": [
                {
                    "cap_pair_outcome_reclassifications": cap,
                    "includes_zero": net - 2 * cap <= 0 <= net + 2 * cap,
                    "lower_discordant_difference": rounded(max(-1.0, (net - 2 * cap) / pairs), 9),
                    "upper_discordant_difference": rounded(min(1.0, (net + 2 * cap) / pairs), 9),
                }
                for cap in cap_values
                if pairs
            ],
            "non_identifiability": "noise/selection non-identified; bounds, not corrections",
        }
    return out


def pair_conclusion(overall: dict[str, Any], same_generator: dict[str, Any]) -> dict[str, Any]:
    """Machine-readable post hoc robustness class for an operational pair contrast."""
    if overall["pairs"] < MIN_INFORMATIVE_CLUSTERS:
        verdict = "uninformative"
        reason = "fewer than 30 complete pairs"
    elif overall["discordant_difference"] == 0:
        verdict = "fragile"
        reason = "the observed discordant difference is exactly zero"
    elif same_generator["pairs"] == 0:
        verdict = "fragile"
        reason = "no same-generator pairs exist, so generator confounding cannot be checked"
    elif same_generator["pairs"] < MIN_INFORMATIVE_CLUSTERS:
        verdict = "uninformative"
        reason = "fewer than 30 same-generator pairs"
    elif sign_of(same_generator["discordant_difference"] or 0.0) != sign_of(
        overall["discordant_difference"]
    ):
        verdict = "fragile"
        reason = "the same-generator subset does not preserve the overall sign"
    else:
        five_percent = next(
            (
                cap
                for cap in overall["noise_partial_identification"]["cap_intervals"]
                if cap["cap_pair_outcome_reclassifications"] >= math.ceil(overall["pairs"] * 0.05)
            ),
            None,
        )
        if five_percent is not None and not five_percent["includes_zero"]:
            verdict = "robust"
            reason = "same-generator sign and five-percent noise interval exclude zero; not causal"
        else:
            verdict = "fragile"
            reason = "the deterministic five-percent pair-outcome-noise interval includes zero"
    return {
        "conclusion": verdict,
        "interpretation": "operational pair discrimination only; not semantic or causal evidence",
        "reason": reason,
    }


def pair_analysis(rows: list[Row], preds: list[list[Violation]]) -> dict[str, Any]:
    flags = {trace["trace_id"]: bool(pred) for (_, trace), pred in zip(rows, preds, strict=True)}
    groups = pair_groups(rows)
    out: dict[str, Any] = {"overall": outcome_counts(groups, flags)}
    strata: dict[str, dict[str, list[Row]]] = {"same_generator": {}, "different_generator": {}}
    transitions: dict[str, dict[str, list[Row]]] = {}
    for key, group in groups.items():
        clean = next(row for row in group if row[1]["label"] == "clean")
        failed = next(row for row in group if row[1]["label"] != "clean")
        relation = (
            "same_generator"
            if clean[1]["generator"] == failed[1]["generator"]
            else "different_generator"
        )
        strata[relation][key] = group
        transition = clean[1]["generator"] + " -> " + failed[1]["generator"]
        transitions.setdefault(transition, {})[key] = group
    out["generator_stratified"] = {
        name: outcome_counts(groups, flags) for name, groups in sorted(strata.items())
    }
    out["generator_transition_stratified"] = {
        name: outcome_counts(groups, flags, include_noise=False)
        for name, groups in sorted(transitions.items())
    }
    matched = out["generator_stratified"]["same_generator"]
    out["generator_matched_conclusion"] = {
        "conclusion": (
            "uninformative" if matched["pairs"] < MIN_INFORMATIVE_CLUSTERS else "descriptive"
        ),
        "reason": (
            "fewer than 30 same-generator pairs"
            if matched["pairs"] < MIN_INFORMATIVE_CLUSTERS
            else ("small descriptive operational control, not causal evidence")
        ),
    }
    out["robustness_conclusion"] = pair_conclusion(out["overall"], matched)
    return out


def length_flags(rows: list[Row]) -> dict[str, bool]:
    """Flag the longer argument vector in each pair; equal lengths are unflagged."""
    flags: dict[str, bool] = {}
    for group in pair_groups(rows).values():
        counts = [(row, scalar_leaf_count(row[1]["call"]["args"])) for row in group]
        high = max(count for _, count in counts)
        equal = counts[0][1] == counts[1][1]
        for row, count in counts:
            flags[row[1]["trace_id"]] = False if equal else count == high
    return flags


# fmt: off
def build_pair_sections(
    prediction_context: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    card13, card14, card15 = map(read_card, CARD_NAMES)
    corrections: list[dict[str, Any]] = []

    def correction(
        protocol: str, test: str, legacy: dict[str, Any], alpha: float, got: dict[str, Any]
    ) -> None:
        plus, minus = int(legacy["failed_only_flagged"]), int(legacy["passed_only_flagged"])
        exact = exact_sign_fraction(plus, minus)
        count_keys = ("failed_only_flagged", "pairs", "passed_only_flagged", "ties")
        corrections.append({
            "counts": {
                "failed_only_flagged": plus, "pairs": legacy["pairs"],
                "passed_only_flagged": minus, "ties": legacy["ties"]},
            "exact_p_fraction": fraction_pair(exact), "exact_p_unrounded": float(exact),
            "legacy_p": legacy["p"],
            "legacy_rounding": (
                "legacy value is zero only because the frozen writer rounded to six places"
                if legacy["p"] == 0 else "legacy value is rounded or floating-point serialized"),
            "protocol": protocol,
            "recomputed_counts_match_legacy": all(
                int(legacy[key]) == int(got[key]) for key in count_keys),
            "support_direction_unchanged": (
                (plus > minus and float(exact) < alpha)
                == bool(legacy.get("supported", legacy.get("descriptive_supported", False)))),
            "test": test})

    def simple_section(protocol, rows, context, card, prefix, alpha):
        models = {}
        for model, preds in sorted(context["models"].items()):
            test = f"{prefix}_{model}"
            models[model] = pair_analysis(rows, preds)
            correction(protocol, test, card["tests"][test], alpha, models[model]["overall"])
        cheap = {
            name: pair_analysis(rows, x13.predictions(rows, getattr(x13, name)))
            for name in FIXED_CHEAP_ARMS}
        return {"cheap_controls": cheap, "model_pair_controls": models}

    context13, context14 = prediction_context["1.3"], prediction_context["1.4"]
    sections = {
        "1.3": simple_section(
            "1.3", context13["rows"], context13, card13, "h12", CORRECTED_ALPHA_13),
        "1.4": simple_section(
            "1.4", context14["rows"], context14, card14, "h14", CORRECTED_ALPHA_14)}

    context15 = prediction_context["1.5"]
    rows15 = context15["rows"]
    h16_rows = x15.h16_primary_rows(rows15)
    model_entries = {}
    for model, preds in sorted(context15["models"].items()):
        test = f"h16_{model}"
        subset = x15.aligned_subset(rows15, preds, h16_rows)
        model_entries[model] = pair_analysis(h16_rows, subset)
        legacy = dict(card15["tests"][test])
        legacy["supported"] = legacy.get("descriptive_supported", False)
        correction("1.5", test, legacy, CORRECTED_ALPHA_15, model_entries[model]["overall"])
    cheap_functions: dict[str, Callable[[Any, Any], list[Violation]]] = {
        "flag_everything": x13.flag_everything, "flag_nothing": x13.flag_nothing,
        "rules_literal": x13.rules_literal, "schema_only": x13.schema_only}
    cheap_entries = {}
    for name, arm in cheap_functions.items():
        preds = x13.predictions(rows15, arm)
        cheap_entries[name] = pair_analysis(h16_rows, x15.aligned_subset(rows15, preds, h16_rows))
        correction(
            "1.5", f"cheap_pair_controls/{name}", card15["cheap_pair_controls"][name],
            CORRECTED_ALPHA_15, cheap_entries[name]["overall"])
    length_marks = length_flags(h16_rows)
    cheap_entries["flag_length"] = {
        **outcome_counts(pair_groups(h16_rows), length_marks),
        "generator_stratified": "not computed: pair-context arm; frozen card holds contrast"}
    correction(
        "1.5", "cheap_pair_controls/flag_length", card15["cheap_pair_controls"]["flag_length"],
        CORRECTED_ALPHA_15, cheap_entries["flag_length"])
    model_all_entries = {
        model: pair_analysis(rows15, preds) for model, preds in sorted(context15["models"].items())}
    cheap_all_entries = {}
    for name, arm in cheap_functions.items():
        cheap_all_entries[name] = pair_analysis(rows15, x13.predictions(rows15, arm))
    all_length_marks = length_flags(rows15)
    cheap_all_entries["flag_length"] = {
        "overall": outcome_counts(pair_groups(rows15), all_length_marks),
        "status": "overall only; pair-context surface control, descriptive"}
    sections["1.5"] = {
        "cheap_controls": cheap_entries,
        "cheap_controls_all_matched_pairs_descriptive": cheap_all_entries,
        "h16_primary_rows": len(h16_rows),
        "model_pair_controls": model_entries,
        "model_pair_controls_all_matched_pairs_descriptive": model_all_entries}
    return sections, corrections
# fmt: on


def conclusion_summary(
    cost_entries: dict[str, Any], pair_sections: dict[str, Any]
) -> dict[str, Any]:
    counts = {"robust": 0, "fragile": 0, "uninformative": 0}
    for entry in cost_entries.values():
        counts[entry["conclusion"]["conclusion"]] += 1
    pair_counts = {"descriptive": 0, "uninformative": 0}
    for section in pair_sections.values():
        for block in section.get("model_pair_controls", {}).values():
            pair_counts[block["generator_matched_conclusion"]["conclusion"]] += 1
    # fmt: off
    return {
        "cost_comparison_conclusions": counts,
        "primary_pair_generator_matched_conclusions": pair_counts,
        "rules": {
            "robust": "direction survives collapse-first dependence and five-percent noise",
            "fragile": "a directional frozen result fails one robustness condition",
            "uninformative": "frozen non-separation or too few effective independent units"}}
    # fmt: on


# fmt: off
def input_hashes() -> dict[str, Any]:
    arm_map = {
        "external13": tuple(x13.MODEL_ARMS), "external14": tuple(x14.MODEL_ARMS),
        "external15": tuple(x15.MODEL_ARMS)}
    evidence_files = {
        "external13_dev_items": "evidence/external13/dev/items.jsonl",
        "external13_dev_traces": "evidence/external13/dev/traces.jsonl",
        "external13_eval_items": "evidence/external13/eval/items.jsonl",
        "external13_eval_traces": "evidence/external13/eval/traces.jsonl",
        "external15_eval_items": "evidence/external15/eval/items.jsonl",
        "external15_eval_traces": "evidence/external15/eval/traces.jsonl"}
    return {
        "cards": {name: sha256_file(ROOT / name) for name in CARD_NAMES},
        "completions": {
            f"{protocol}/{arm}": sha256_file(
                ROOT / "evidence" / protocol / "eval" / arm / "completions.jsonl")
            for protocol, arms in arm_map.items() for arm in arms},
        "evidence": {key: sha256_file(ROOT / name) for key, name in evidence_files.items()}}
# fmt: on


# fmt: off
def build() -> dict[str, Any]:
    cost_entries, prediction_context = build_cost_entries()
    pair_sections, corrections = build_pair_sections(prediction_context)
    return {
        "artifact": "EXTERNAL_ROBUSTNESS.json",
        "conclusions": conclusion_summary(cost_entries, pair_sections),
        "cost_comparison_sensitivity": cost_entries,
        "generation": {
            "deterministic": True, "external_asset_execution": False, "human_labels_created": False,
            "inference_calls": 0, "usd_cost": 0},
        "inputs": input_hashes(),
        "methods": {
            "collapse_first": "row differences collapse to cluster means before sensitivity reads",
            "effective_clusters": "nonempty clusters; upper bound, not proof of independence",
            "rows_per_effective_cluster": "row count divided by nonempty collapsed clusters",
            "unequal_size_design_effect": "n * sum(m^2) / sum(m)^2 over collapsed cluster sizes m",
            "sign_test": "legacy doubled upper-tail exact binomial; ties dropped; exact fraction",
            "noise_caps": "deterministic worst-case row/pair caps, not noise estimates"},
        "label_noise_analysis": {
            "partial_identification_not_correction": True,
            "reason": "checker labels are not independent human truth; noise/selection unobserved",
            "state_space": list(GOLD_LABELS)},
        "pair_control_sensitivity": pair_sections,
        "schema_version": "external-robustness-1",
        "sign_test_corrections": corrections,
        "status": "post hoc sensitivity only; no frozen card/evidence/label/claim corrected"}
# fmt: on


def render(card: dict[str, Any]) -> bytes:
    return card_bytes(card)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.external_robustness")
    parser.add_argument("command", choices=("write", "check"))
    args = parser.parse_args(argv)
    want = render(build())
    if args.command == "write":
        write_bytes(ARTIFACT, want)
        print(f"wrote {ARTIFACT.name}")
        return
    failure = compare_only(ARTIFACT, want)
    if failure is not None:
        print(failure, file=sys.stderr)
        raise SystemExit(1)
    print(f"{ARTIFACT.name} regenerates byte for byte")


if __name__ == "__main__":
    main()
