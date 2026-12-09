"""Protocol 1.4 frame and weighted scoring helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from proctor_schema import Violation

from proctor_eval.external13 import (
    ALPHA,
    EVAL_ITEMS,
    EVAL_SAMPLE_SEED,
    RESAMPLES,
    Row,
    gold_of,
    load_frame,
    matched_sample,
    task_list_sha256,
)
from proctor_eval.external14_spec import (
    EVIDENCE_13,
    EXPECTED_TASK_LIST_SHA256,
    LEVEL,
    TESTS,
)
from proctor_eval.protocol_common import (
    comparison_test as shared_comparison_test,
)
from proctor_eval.protocol_common import (
    label_weight_rounded,
)
from proctor_eval.protocol_common import (
    prevalence as shared_prevalence,
)
from proctor_eval.protocol_common import (
    weighted_losses as shared_weighted_losses,
)
from proctor_eval.score import task_loss


def sample(evidence: Path = EVIDENCE_13) -> list[Row]:
    rows = load_frame("eval", evidence)
    got = matched_sample(rows, EVAL_SAMPLE_SEED, EVAL_ITEMS)
    if task_list_sha256(got) != EXPECTED_TASK_LIST_SHA256:
        raise ValueError("the protocol 1.4 task list is not the protocol 1.3 evaluation sample")
    return got


def prevalence(rows: list[Row]) -> dict[str, Any]:
    return shared_prevalence(
        rows,
        exact_fraction=False,
        weighting=(
            "a clean task carries 2*(1-p) and a failed task 2*p, where p is the marginal "
            "failed-call share of the full evaluation frame; on a one-clean/one-failed "
            "matched pair the weights sum to 2, so the row mean is the per-call estimand"
        ),
    )


def label_weight(label: str, frame: dict[str, Any]) -> float:
    return label_weight_rounded(label, frame)


def weighted_losses(
    rows: list[Row], preds: list[list[Violation]], profile: str, frame: dict[str, Any]
) -> list[float]:
    return shared_weighted_losses(
        rows,
        preds,
        lambda trace, pred: task_loss(gold_of(trace), pred, profile),
        frame,
        label_weight,
    )


def comparison_test(
    model: list[float],
    comparator: list[float],
    clusters: list[str],
    comparator_name: str,
    *,
    resamples: int = RESAMPLES,
) -> dict[str, Any]:
    """Registered H13 comparison on prevalence-weighted losses."""
    return shared_comparison_test(
        model,
        comparator,
        clusters,
        comparator_name,
        level=LEVEL,
        correction=ALPHA / TESTS,
        resamples=resamples,
    )
