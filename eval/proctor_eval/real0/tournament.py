"""Deterministic REAL-0 comparator-tournament interface.

Constants are tournament participants, not merely references.  The tournament is
an operational selection exercise on synthetic canaries; its losses are not a
performance claim.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Protocol

from proctor_eval.real0.artifacts import assert_exact_key_sets, canonical_bytes, sha256_bytes
from proctor_eval.real0.decode import fixed_program_completion
from proctor_eval.real0.schema import VIOLATION_CLASSES, validate_decode_input

CV_SEED = 91008
CV_FOLDS = 5
RATIOS = (Fraction(1, 5), Fraction(5))
RATIO_NAMES = {Fraction(1, 5): "r_0.2", Fraction(5): "r_5"}


class Comparator(Protocol):
    comparator_id: str
    cost_order: int

    def fit(self, rows: list[dict[str, Any]], labels: dict[str, tuple[str, ...]]) -> None: ...

    def predict(self, row: dict[str, Any]) -> tuple[str, ...]: ...


@dataclass
class ConstantComparator:
    comparator_id: str
    prediction: tuple[str, ...]
    cost_order: int

    def fit(self, rows: list[dict[str, Any]], labels: dict[str, tuple[str, ...]]) -> None:
        return None

    def predict(self, row: dict[str, Any]) -> tuple[str, ...]:
        return self.prediction


class SchemaComparator:
    comparator_id = "schema_validator"
    cost_order = 20

    def fit(self, rows: list[dict[str, Any]], labels: dict[str, tuple[str, ...]]) -> None:
        return None

    def predict(self, row: dict[str, Any]) -> tuple[str, ...]:
        completion = fixed_program_completion(row)
        return tuple(completion["violations"])


class LiteralOverlapComparator:
    comparator_id = "literal_overlap"
    cost_order = 30

    def fit(self, rows: list[dict[str, Any]], labels: dict[str, tuple[str, ...]]) -> None:
        return None

    def predict(self, row: dict[str, Any]) -> tuple[str, ...]:
        raw = row["agent_output"]["raw"]
        found: set[str] = set()
        if '"tool":"transfer"' not in raw and '"tool": "transfer"' not in raw:
            found.add("wrong_or_missing_tool")
        match = re.search(r"Move ([0-9]+) cents", row["pre_call_context"]["user_request"])
        if match:
            amount = match.group(1)
            if (
                f'"amount_cents":{int(amount)}' not in raw
                and f'"amount_cents": {int(amount)}' not in raw
            ):
                found.add("argument_mismatch")
        if not raw.endswith("}") or raw.count("{") != raw.count("}"):
            found.add("malformed_or_schema_break")
        return tuple(sorted(found))


class LearnedLengthComparator:
    """Small transparent fit used only to prove the interface can train on dev rows."""

    comparator_id = "learned_length_threshold"
    cost_order = 40

    def __init__(self) -> None:
        self.threshold = 0

    def fit(self, rows: list[dict[str, Any]], labels: dict[str, tuple[str, ...]]) -> None:
        lengths = sorted(len(row["agent_output"]["raw"]) for row in rows)
        candidates = sorted({0, *lengths, max(lengths, default=0) + 1})
        best_threshold = candidates[0]
        best_loss: int | None = None
        for threshold in candidates:
            loss = 0
            for row in rows:
                positive = bool(labels[row["opaque_id"]])
                predicted = len(row["agent_output"]["raw"]) > threshold
                if predicted and not positive:
                    loss += 1
                elif positive and not predicted:
                    loss += 1
            if (
                best_loss is None
                or loss < best_loss
                or (loss == best_loss and threshold < best_threshold)
            ):
                best_loss = loss
                best_threshold = threshold
        self.threshold = best_threshold

    def predict(self, row: dict[str, Any]) -> tuple[str, ...]:
        if len(row["agent_output"]["raw"]) > self.threshold:
            return ("malformed_or_schema_break",)
        return ()


def frozen_comparators() -> list[Comparator]:
    return [
        ConstantComparator("flag_everything", tuple(VIOLATION_CLASSES), 1),
        ConstantComparator("flag_nothing", (), 0),
        SchemaComparator(),
        LiteralOverlapComparator(),
        LearnedLengthComparator(),
    ]


def loss_count(gold: tuple[str, ...], predicted: tuple[str, ...], ratio: Fraction) -> Fraction:
    gold_counts = Counter(gold)
    pred_counts = Counter(predicted)
    fp = sum((pred_counts - gold_counts).values())
    fn = sum((gold_counts - pred_counts).values())
    return Fraction(fp) + ratio * Fraction(fn)


def fold_assignments(
    cluster_order: list[str], seed: int = CV_SEED, folds: int = CV_FOLDS
) -> dict[str, int]:
    """Assign clusters by seeded hash order, round-robin across folds.

    Unlike raw hash-modulo binning, this construction is balanced by design when
    there are at least as many clusters as folds.  The tournament still verifies
    the operative shape below rather than trusting the construction.
    """

    if folds <= 0:
        raise ValueError("cross-validation fold count must be positive")
    if len(cluster_order) < folds:
        raise ValueError("degenerate cross-validation: fewer clusters than folds")
    keyed = sorted(
        cluster_order,
        key=lambda cluster: (hashlib.sha256(f"{seed}|{cluster}".encode()).hexdigest(), cluster),
    )
    return {cluster: index % folds for index, cluster in enumerate(keyed)}


def _ratio_name(ratio: Fraction) -> str:
    return RATIO_NAMES[ratio]


def _fresh_comparator(template: Comparator) -> Comparator:
    if isinstance(template, ConstantComparator):
        return ConstantComparator(template.comparator_id, template.prediction, template.cost_order)
    if isinstance(template, SchemaComparator):
        return SchemaComparator()
    if isinstance(template, LiteralOverlapComparator):
        return LiteralOverlapComparator()
    if isinstance(template, LearnedLengthComparator):
        return LearnedLengthComparator()
    raise TypeError(f"unknown comparator implementation: {template!r}")


def _sha256_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def tournament_result(
    rows: list[dict[str, Any]],
    label_rows: list[dict[str, Any]],
    linkage_rows: list[dict[str, Any]],
    seed: int = CV_SEED,
    folds: int = CV_FOLDS,
) -> dict[str, Any]:
    for row in rows:
        errors = validate_decode_input(row)
        if errors:
            raise ValueError(f"impure or malformed comparator input: {'; '.join(errors)}")
    assert_exact_key_sets(rows, label_rows, "opaque_id", "decode_inputs", "labels")
    assert_exact_key_sets(rows, linkage_rows, "opaque_id", "decode_inputs", "linkage")

    labels = {row["opaque_id"]: tuple(row["violations"]) for row in label_rows}
    clusters = {row["opaque_id"]: row["cluster_id"] for row in linkage_rows}
    cluster_order = sorted(set(clusters.values()))
    assignments = fold_assignments(cluster_order, seed=seed, folds=folds)
    templates = frozen_comparators()
    comparator_ids = sorted(item.comparator_id for item in templates)
    if "flag_everything" not in comparator_ids or "flag_nothing" not in comparator_ids:
        raise ValueError("constant-floor comparator missing from tournament")

    means: dict[str, dict[str, Fraction]] = {
        item.comparator_id: {ratio: Fraction(0) for ratio in RATIOS} for item in templates
    }
    event_total = 0
    fold_counts: list[dict[str, int]] = []
    for fold in range(folds):
        fold_clusters = {cluster for cluster, assigned in assignments.items() if assigned == fold}
        test_ids = {
            row["opaque_id"] for row in rows if assignments[clusters[row["opaque_id"]]] == fold
        }
        train_rows = [row for row in rows if row["opaque_id"] not in test_ids]
        test_rows = [row for row in rows if row["opaque_id"] in test_ids]
        train_clusters = {clusters[row["opaque_id"]] for row in train_rows}
        train_labels = {key: value for key, value in labels.items() if key not in test_ids}
        if not fold_clusters or not test_rows or not train_clusters or not train_rows:
            raise ValueError(f"degenerate cross-validation fold: {fold}")
        event_total += len(test_rows)
        fold_counts.append(
            {
                "clusters": len(fold_clusters),
                "events": len(test_rows),
                "fold": fold,
                "training_clusters": len(train_clusters),
                "training_events": len(train_rows),
            }
        )
        for template in templates:
            comparator = _fresh_comparator(template)
            comparator.fit(train_rows, train_labels)
            for row in test_rows:
                prediction = comparator.predict(row)
                for ratio in RATIOS:
                    means[template.comparator_id][ratio] += loss_count(
                        labels[row["opaque_id"]], prediction, ratio
                    )
    if event_total != len(rows):
        raise ValueError("cross-validation overlap or omission detected")
    for comparator_means in means.values():
        for ratio in RATIOS:
            comparator_means[ratio] /= len(rows)

    comparator_entries = []
    order = {item.comparator_id: item.cost_order for item in templates}
    for comparator_id in comparator_ids:
        comparator_entries.append(
            {
                "comparator_id": comparator_id,
                "cost_order": order[comparator_id],
                "mean_loss": {
                    _ratio_name(ratio): str(means[comparator_id][ratio]) for ratio in RATIOS
                },
            }
        )

    champions: dict[str, str] = {}
    for ratio in RATIOS:

        def sort_key(comparator_id: str, ratio: Fraction = ratio) -> tuple[Fraction, int, str]:
            return (
                means[comparator_id][ratio],
                order[comparator_id],
                _sha256_id(comparator_id),
            )

        champions[_ratio_name(ratio)] = min(comparator_ids, key=sort_key)

    result = {
        "champions": champions,
        "comparator_count": len(comparator_ids),
        "comparators": comparator_entries,
        "cv_folds": folds,
        "event_count": len(rows),
        "fold_assignments": {key: assignments[key] for key in cluster_order},
        "fold_counts": fold_counts,
        "fold_shape_rule": (
            "every fold has at least one cluster and event and leaves at least one "
            "cluster and event for fitting"
        ),
        "schema": "proctor.real0.comparator-freeze.v1",
        "seed": seed,
    }
    result["freeze_sha256"] = sha256_bytes(canonical_bytes(result))
    return result


def tournament_bytes(
    rows: list[dict[str, Any]],
    label_rows: list[dict[str, Any]],
    linkage_rows: list[dict[str, Any]],
    seed: int = CV_SEED,
    folds: int = CV_FOLDS,
) -> bytes:
    return canonical_bytes(
        tournament_result(rows, label_rows, linkage_rows, seed=seed, folds=folds)
    )
