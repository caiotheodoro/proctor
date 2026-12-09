"""Helpers shared by the external protocols and protocol 2.0. Behaviour is pinned by each card."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

from proctor_schema import Violation

from proctor_eval.robust import second_readings
from proctor_eval.stress import cluster_interval
from proctor_eval.stress12 import POWER, detectable, recipe_means, sign_flip

Row = tuple[dict[str, Any], dict[str, Any]]


def rank(seed: int | str, key: str) -> str:
    return hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()


def clusters_of(rows: list[Row], key: str = "item_id") -> list[str]:
    """Cluster keys in row order; protocol 1.3 uses item_id and 1.5 cluster_id."""
    return [trace[key] for _, trace in rows]


def schema_sha(schema: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


def system_sha(system: str) -> str:
    return hashlib.sha256(system.encode()).hexdigest()


def prevalence(rows: list[Row], *, exact_fraction: bool, weighting: str) -> dict[str, Any]:
    failed = sum(1 for _, trace in rows if trace["label"] != "clean")
    total = len(rows)
    frac = Fraction(failed, total) if total else Fraction(0)
    clean = 1 - frac
    out = {
        "clean_rows": total - failed,
        "failed_rate": round(float(frac), 9),
        "failed_rows": failed,
        "rows": total,
        "scaled_weight_clean": round(float(2 * clean), 9),
        "scaled_weight_failed": round(float(2 * frac), 9),
        "weighting": weighting,
    }
    if exact_fraction:
        out["failed_fraction_exact"] = [frac.numerator, frac.denominator]
    return out


def label_weight_rounded(label: str, frame: dict[str, Any]) -> float:
    """Protocol 1.4 reads the nine-place rounded weight pinned by its card."""
    return float(frame["scaled_weight_clean" if label == "clean" else "scaled_weight_failed"])


def label_weight_exact(label: str, frame: dict[str, Any]) -> Fraction:
    """Protocol 1.5 uses the exact fractional weight."""
    failed = Fraction(int(frame["failed_rows"]), int(frame["rows"]))
    return 2 * (1 - failed) if label == "clean" else 2 * failed


def weighted_losses(
    rows: list[Row],
    preds: list[list[Violation]],
    loss: Callable[[dict[str, Any], list[Violation]], float | Fraction],
    frame: dict[str, Any],
    weight: Callable[[str, dict[str, Any]], float | Fraction],
) -> list[float]:
    out = []
    for (_, trace), pred in zip(rows, preds, strict=True):
        value = loss(trace, pred) * weight(trace["label"], frame)
        out.append(float(value))
    return out


def weighted_mean(values: list[float]) -> dict[str, Any]:
    return {"mean": round(sum(values) / len(values), 6), "n": len(values)}


def comparison_test(
    model: list[float],
    comparator: list[float],
    clusters: list[str],
    comparator_name: str,
    *,
    level: float,
    correction: float,
    resamples: int,
    bootstrap_seed: int | None = None,
    sign_flips: int | None = None,
    sign_flip_seed: int | None = None,
) -> dict[str, Any]:
    """Paired cluster comparison shared by protocols 1.4 and 1.5."""
    interval_kwargs: dict[str, Any] = {"resamples": resamples}
    if bootstrap_seed is not None:
        interval_kwargs["seed"] = bootstrap_seed
    test = cluster_interval(model, comparator, clusters, level, **interval_kwargs)
    diffs = [
        a - b
        for a, b in zip(
            recipe_means(model, clusters), recipe_means(comparator, clusters), strict=True
        )
    ]
    flip_kwargs: dict[str, Any] = {}
    if sign_flips is not None:
        flip_kwargs["flips"] = sign_flips
    if sign_flip_seed is not None:
        flip_kwargs["seed"] = sign_flip_seed
    p = sign_flip(diffs, **flip_kwargs)
    test["comparator"] = comparator_name
    test["minimum_detectable_difference"] = detectable(diffs, correction)
    test["power_for_detectable_difference"] = POWER
    test["second_readings"] = second_readings(model, comparator, clusters, level)
    test["sign_flip_p"] = p
    if p < correction and test["outcome"] == "below":
        test["verdict"] = "supported"
    elif p < correction and test["outcome"] == "above":
        test["verdict"] = "reversed"
    else:
        test["verdict"] = "not_separated"
    return test


def card_bytes(card: dict[str, Any]) -> bytes:
    return (json.dumps(card, indent=2, sort_keys=True) + "\n").encode()


def write_bytes(path: Path, want: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(want)


def compare_only(path: Path, want: bytes) -> str | None:
    """None when `path` holds exactly `want`; otherwise a one-line reason. Never writes."""
    if not path.is_file():
        return f"{path.name} is missing"
    return None if path.read_bytes() == want else f"{path.name} does not regenerate byte for byte"
