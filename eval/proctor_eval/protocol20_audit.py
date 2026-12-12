"""Pure protocol-2.0 audit-case and reader-agreement machinery.

Nothing in this module writes an audit case file, creates labels, or treats fixture labels as
human evidence.  Case generation is a pure function of caller-supplied eval rows and aligned
predictions; label-file validation accepts only strict JSONL with exact keys and explicit
per-row human-reader provenance.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter
from typing import Any

from proctor_schema import Task, Trace, Violation

from proctor_eval.protocol20_exact import _exact_int, _exact_key_set, _exact_str
from proctor_eval.protocol_common import rank
from proctor_eval.strict_json import strict_json_lines

P20_AUDIT_CASE_SCHEMA = "protocol20.audit_case.v0-prefreeze-machinery"
P20_AUDIT_LABELS = ("correct", "incorrect", "unclear")
READER_ROLE_SHAPE = re.compile(r"reader-[a-z]")
_IDENTITY_KEYS = {"affiliation", "email", "employer", "name", "organization"}


def _require_rows(rows: list[tuple[Task, Trace]]) -> None:
    if type(rows) is not list or not rows:
        raise ValueError("audit cases need a nonempty row list")
    if not all(type(row) is tuple and len(row) == 2 for row in rows):
        raise ValueError("audit rows are (Task, Trace) pairs")
    ids = [task.task_id for task, _trace in rows]
    if not all(_exact_str(task_id) and task_id for task_id in ids):
        raise ValueError("audit task ids are nonempty exact strings")
    if len(set(ids)) != len(ids):
        raise ValueError("audit task ids are duplicated")


def audit_case_id(task_id: str) -> str:
    if not _exact_str(task_id) or not task_id:
        raise ValueError("audit case ids derive from a nonempty exact task id")
    return "p20audit-" + hashlib.sha256(task_id.encode()).hexdigest()[:16]


def select_audit_rows(
    rows: list[tuple[Task, Trace]], seed: int, limit: int
) -> list[tuple[Task, Trace]]:
    """Deterministic simple sample without replacement; seed and limit are explicit inputs."""
    _require_rows(rows)
    if not _exact_int(seed):
        raise ValueError("audit selection seed is an exact integer")
    if not _exact_int(limit) or limit <= 0:
        raise ValueError("audit selection limit is a positive exact integer")
    ordered = sorted(rows, key=lambda row: rank(seed, row[0].task_id))
    return ordered[: min(limit, len(ordered))]


def _json_violations(predictions: list[Violation], row_index: int) -> list[dict[str, Any]]:
    if type(predictions) is not list or not all(type(item) is Violation for item in predictions):
        raise ValueError(f"predictions for audit row {row_index + 1} are not Violation objects")
    return [item.model_dump(mode="json", by_alias=True) for item in predictions]


def audit_cases(
    rows: list[tuple[Task, Trace]],
    predictions_by_row: list[list[Violation]],
    seed: int,
    limit: int,
) -> list[dict[str, Any]]:
    """Blinded audit cases as pure data.

    The case carries the request, tool catalog, trace, fixture context, and the detector
    output being read.  It omits the task id and gold violations.  This function deliberately
    has no path argument and writes nothing.
    """
    _require_rows(rows)
    if type(predictions_by_row) is not list or len(predictions_by_row) != len(rows):
        raise ValueError("audit predictions must align one-to-one with eval rows")
    selected_ids = {task.task_id for task, _trace in select_audit_rows(rows, seed, limit)}
    selected = [
        (index, task, trace)
        for index, (task, trace) in enumerate(rows)
        if task.task_id in selected_ids
    ]
    out = []
    for index, task, trace in selected:
        out.append(
            {
                "case_id": audit_case_id(task.task_id),
                "case_schema": P20_AUDIT_CASE_SCHEMA,
                "fixture": task.fixture,
                "predicted_violations": _json_violations(predictions_by_row[index], index),
                "request": task.request,
                "signature": task.signature,
                "tools": [tool.model_dump(mode="json") for tool in task.tools],
                "trace": trace.model_dump(mode="json"),
            }
        )
    return sorted(out, key=lambda row: row["case_id"])


def audit_cases_bytes(cases: list[dict[str, Any]]) -> bytes:
    """Canonical JSONL bytes for already generated cases; still no filesystem write."""
    if type(cases) is not list or not all(type(row) is dict for row in cases):
        raise ValueError("audit case bytes need a list of case objects")
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in cases).encode()


def _labels_exact(labels: tuple[str, ...]) -> tuple[str, ...]:
    if (
        type(labels) is not tuple
        or not labels
        or not all(_exact_str(label) and label for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("audit labels are a nonempty tuple of distinct exact strings")
    return labels


def validate_reader_labels_text(
    text: str,
    expected_cases: list[dict[str, Any]],
    *,
    labels: tuple[str, ...] = P20_AUDIT_LABELS,
    reader_kind: str = "human",
) -> dict[str, Any]:
    """Validate one strict-JSONL reader file and return labels keyed by blinded case id.

    The registered shape is exactly `case_id`, `audit_label`, `rationale`, `reader`, and
    `reader_kind`.  Every row must carry the same privacy-preserving role id such as
    `reader-a`; names, employers, email addresses, agent provenance, missing cases, extra
    cases, duplicate keys, foreign keys, and duplicate case ids are validation failures.
    """
    labels = _labels_exact(labels)
    if not _exact_str(reader_kind) or not reader_kind:
        raise ValueError("reader kind is a nonempty exact string")
    if type(expected_cases) is not list or not expected_cases:
        raise ValueError("reader validation needs the expected case list")
    expected_ids = []
    for row in expected_cases:
        if type(row) is not dict or not _exact_str(row.get("case_id")):
            raise ValueError("every expected audit case carries an exact case_id")
        expected_ids.append(row["case_id"])
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("expected audit cases duplicate a case_id")
    try:
        rows = strict_json_lines(text, "protocol20 audit labels")
    except ValueError as exc:
        raise ValueError(f"reader labels are not strict JSONL: {exc}") from exc
    required = {"audit_label", "case_id", "rationale", "reader", "reader_kind"}
    if not rows:
        raise ValueError("reader labels are empty")
    if any(type(row) is not dict for row in rows):
        raise ValueError("reader labels must be one JSON object per row")
    for index, row in enumerate(rows, 1):
        if set(row) != required:
            raise ValueError(f"reader row {index} does not carry exactly the registered keys")
        if any(str(key).lower() in _IDENTITY_KEYS for key in row):
            raise ValueError(f"reader row {index} carries personal identity")
        if not _exact_str(row["case_id"]) or not row["case_id"]:
            raise ValueError(f"reader row {index} case_id is not a nonempty exact string")
        if not _exact_str(row["audit_label"]):
            raise ValueError(f"reader row {index} audit_label is not an exact string")
        if not _exact_str(row["reader"]) or not _exact_str(row["reader_kind"]):
            raise ValueError(f"reader row {index} reader provenance is not exact strings")
        if not _exact_str(row["rationale"]):
            raise ValueError(f"reader row {index} rationale is not an exact string")
    case_ids = [row["case_id"] for row in rows]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("reader labels hold a duplicate case_id")
    missing = sorted(set(expected_ids) - set(case_ids))
    extra = sorted(set(case_ids) - set(expected_ids))
    if missing or extra:
        detail = f"missing {missing[0]}" if missing else f"extra {extra[0]}"
        raise ValueError(f"reader labels do not cover the case file exactly once: {detail}")
    readers = {row["reader"] for row in rows}
    if any(
        not _exact_str(reader) or READER_ROLE_SHAPE.fullmatch(reader) is None for reader in readers
    ):
        raise ValueError("reader rows need privacy-preserving role ids such as reader-a")
    if len(readers) != 1:
        raise ValueError("one reader file must carry exactly one distinct reader role id")
    if any(row["reader_kind"] != reader_kind for row in rows):
        raise ValueError(f"every reader row must mark reader_kind {reader_kind!r}")
    out = {}
    for index, row in enumerate(rows, 1):
        if row["audit_label"] not in labels:
            raise ValueError(f"reader row {index} carries an unregistered audit label")
        if not _exact_str(row["rationale"]) or not row["rationale"].strip():
            raise ValueError(f"reader row {index} has no rationale")
        out[row["case_id"]] = {
            "audit_label": row["audit_label"],
            "rationale": row["rationale"].strip(),
        }
    return {"labels": out, "reader": next(iter(readers)), "reader_kind": reader_kind}


def require_independent_readers(
    left: dict[str, Any], right: dict[str, Any]
) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Validate a two-reader pair and return aligned labels in sorted case order."""
    for name, block in (("left", left), ("right", right)):
        if type(block) is not dict or type(block.get("labels")) is not dict:
            raise ValueError(f"{name} reader block is malformed")
        if not all(type(item) is dict for item in block["labels"].values()):
            raise ValueError(f"{name} reader label rows are malformed")
        if not _exact_str(block.get("reader")):
            raise ValueError(f"{name} reader id is missing")
    if left["reader"] == right["reader"]:
        raise ValueError("audit readers are not independent role ids")
    left_ids = set(left["labels"])
    right_ids = set(right["labels"])
    if left_ids != right_ids or not left_ids:
        raise ValueError("independent readers do not cover the same nonempty case set")
    order = sorted(left_ids)
    left_labels = {case_id: left["labels"][case_id].get("audit_label") for case_id in order}
    right_labels = {case_id: right["labels"][case_id].get("audit_label") for case_id in order}
    if not all(_exact_str(value) for value in left_labels.values()) or not all(
        _exact_str(value) for value in right_labels.values()
    ):
        raise ValueError("reader labels are not exact strings")
    return left_labels, right_labels, order


def cohens_kappa(left: list[str], right: list[str]) -> float | None:
    """Cohen's κ over the joint label set; None when expected agreement is degenerate."""
    if (
        type(left) is not list
        or type(right) is not list
        or len(left) != len(right)
        or not left
        or not all(_exact_str(item) and item for item in [*left, *right])
    ):
        raise ValueError("kappa needs aligned nonempty exact-string label vectors")
    keys = sorted(set(left) | set(right))
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / n
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(left_counts[key] * right_counts[key] for key in keys) / n**2
    if expected == 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def _quantile(sorted_values: list[float], q: float) -> float:
    return sorted_values[int(q * (len(sorted_values) - 1))]


def _cluster_indices(clusters: list[str]) -> tuple[list[str], dict[str, list[int]]]:
    grouped: dict[str, list[int]] = {}
    for index, cluster in enumerate(clusters):
        grouped.setdefault(cluster, []).append(index)
    return sorted(grouped), grouped


def _exact_finite_float(value: object) -> bool:
    return type(value) is float and math.isfinite(value)


def validate_two_reader_analysis(block: object) -> None:
    """Fail closed unless a block is exactly the complete two-reader analysis shape.

    This is an admission validator for already computed analysis objects.  It checks the
    complete shape and every internal count/rate/confusion/bootstrap consistency invariant
    that can be checked without re-reading labels; it does not create or repair evidence.
    """
    required = {
        "agreement",
        "confusion_left_then_right",
        "disagreement",
        "kappa",
        "readers",
    }
    if not _exact_key_set(block, required):
        raise ValueError("two-reader audit analysis does not carry exactly the registered keys")
    assert isinstance(block, dict)

    readers = block["readers"]
    if (
        type(readers) is not list
        or len(readers) != 2
        or not all(
            _exact_str(reader) and READER_ROLE_SHAPE.fullmatch(reader) is not None
            for reader in readers
        )
        or readers[0] == readers[1]
        or readers != sorted(readers)
    ):
        raise ValueError("two-reader audit analysis readers are not two sorted distinct roles")

    agreement = block["agreement"]
    if not _exact_key_set(agreement, {"agree", "bootstrap95", "cases", "rate"}):
        raise ValueError("two-reader audit agreement does not carry exactly the registered keys")
    assert isinstance(agreement, dict)
    cases = agreement["cases"]
    agree = agreement["agree"]
    if not _exact_int(cases) or cases <= 0:
        raise ValueError("two-reader audit cases are not a positive exact integer")
    if not _exact_int(agree) or not 0 <= agree <= cases:
        raise ValueError("two-reader audit agreement count is inconsistent with its cases")
    if not _exact_finite_float(agreement["rate"]) or agreement["rate"] != agree / cases:
        raise ValueError("two-reader audit agreement rate is inconsistent with its counts")

    agreement_bootstrap = agreement["bootstrap95"]
    if not _exact_key_set(agreement_bootstrap, {"hi", "lo", "resamples", "seed"}):
        raise ValueError(
            "two-reader agreement bootstrap does not carry exactly the registered keys"
        )
    assert isinstance(agreement_bootstrap, dict)
    resamples = agreement_bootstrap["resamples"]
    seed = agreement_bootstrap["seed"]
    if not _exact_int(resamples) or resamples <= 0 or not _exact_int(seed):
        raise ValueError("two-reader audit bootstrap resamples/seed are not exact integers")
    for name in ("lo", "hi"):
        value = agreement_bootstrap[name]
        if not _exact_finite_float(value) or not 0.0 <= value <= 1.0:
            raise ValueError("two-reader agreement bootstrap bounds are not exact finite rates")
    if agreement_bootstrap["lo"] > agreement_bootstrap["hi"]:
        raise ValueError("two-reader agreement bootstrap interval is reversed")

    disagreement = block["disagreement"]
    if not _exact_key_set(disagreement, {"case_ids", "cases", "rate"}):
        raise ValueError("two-reader audit disagreement does not carry exactly the registered keys")
    assert isinstance(disagreement, dict)
    disagreement_cases = disagreement["cases"]
    if not _exact_int(disagreement_cases) or disagreement_cases != cases - agree:
        raise ValueError("two-reader audit disagreement count is inconsistent with agreement")
    if (
        not _exact_finite_float(disagreement["rate"])
        or disagreement["rate"] != disagreement_cases / cases
    ):
        raise ValueError("two-reader audit disagreement rate is inconsistent with its counts")
    case_ids = disagreement["case_ids"]
    if (
        type(case_ids) is not list
        or len(case_ids) != disagreement_cases
        or len(set(case_ids)) != len(case_ids)
        or case_ids != sorted(case_ids)
        or not all(_exact_str(case_id) and case_id for case_id in case_ids)
    ):
        raise ValueError("two-reader disagreement ids do not exactly match its count")

    confusion = block["confusion_left_then_right"]
    if type(confusion) is not dict or not confusion:
        raise ValueError("two-reader confusion matrix is a nonempty object")
    if not all(_exact_str(left) and left in P20_AUDIT_LABELS for left in confusion):
        raise ValueError("two-reader confusion rows carry an unregistered label")
    total = 0
    diagonal = 0
    for left, row in confusion.items():
        if type(row) is not dict or not row:
            raise ValueError("two-reader confusion rows are nonempty objects")
        if not all(_exact_str(right) and right in P20_AUDIT_LABELS for right in row):
            raise ValueError("two-reader confusion columns carry an unregistered label")
        if not all(_exact_int(count) and count > 0 for count in row.values()):
            raise ValueError("two-reader confusion counts are not positive exact integers")
        assert isinstance(row, dict)
        total += sum(row.values())
        diagonal += row.get(left, 0)
    if total != cases or diagonal != agree or total - diagonal != disagreement_cases:
        raise ValueError("two-reader confusion counts are inconsistent with agreement counts")

    left_marginals = {
        label: sum(row.values()) for label, row in confusion.items() if isinstance(row, dict)
    }
    right_marginals: dict[str, int] = {}
    for row in confusion.values():
        assert isinstance(row, dict)
        for label, count in row.items():
            right_marginals[label] = right_marginals.get(label, 0) + count
    confusion_labels = sorted(set(left_marginals) | set(right_marginals))
    observed = diagonal / cases
    expected = (
        sum(
            left_marginals.get(label, 0) * right_marginals.get(label, 0)
            for label in confusion_labels
        )
        / cases**2
    )
    confusion_kappa = None if expected == 1.0 else (observed - expected) / (1.0 - expected)

    kappa = block["kappa"]
    if not _exact_key_set(kappa, {"bootstrap95", "value"}):
        raise ValueError("two-reader audit kappa does not carry exactly the registered keys")
    assert isinstance(kappa, dict)
    kappa_value = kappa["value"]
    if kappa_value is not None and not _exact_finite_float(kappa_value):
        raise ValueError("two-reader audit kappa is neither null nor an exact finite float")
    if kappa_value != confusion_kappa:
        raise ValueError("two-reader audit kappa is inconsistent with its confusion matrix")
    kappa_bootstrap = kappa["bootstrap95"]
    if not _exact_key_set(
        kappa_bootstrap, {"degenerate_resamples", "hi", "lo", "resamples", "seed"}
    ):
        raise ValueError("two-reader kappa bootstrap does not carry exactly the registered keys")
    assert isinstance(kappa_bootstrap, dict)
    degenerate = kappa_bootstrap["degenerate_resamples"]
    if (
        not _exact_int(degenerate)
        or not 0 <= degenerate <= resamples
        or kappa_bootstrap["resamples"] != resamples
        or kappa_bootstrap["seed"] != seed
    ):
        raise ValueError("two-reader kappa bootstrap metadata is inconsistent")
    kappa_lo = kappa_bootstrap["lo"]
    kappa_hi = kappa_bootstrap["hi"]
    if kappa_lo is None or kappa_hi is None:
        if kappa_lo is not None or kappa_hi is not None or degenerate != resamples:
            raise ValueError("null kappa bootstrap bounds require every replicate to be degenerate")
    else:
        if (
            not _exact_finite_float(kappa_lo)
            or not _exact_finite_float(kappa_hi)
            or kappa_lo > kappa_hi
            or degenerate == resamples
        ):
            raise ValueError("two-reader kappa bootstrap bounds are inconsistent or reversed")
    if kappa_value is None and (
        degenerate != resamples or kappa_lo is not None or kappa_hi is not None
    ):
        raise ValueError(
            "a degenerate point kappa is inconsistent with nondegenerate bootstrap bounds"
        )


def two_reader_analysis(
    left: dict[str, Any],
    right: dict[str, Any],
    case_clusters: dict[str, str],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """κ, disagreement, and cluster-bootstrap algebra for two validated human readers.

    Clusters are resampled with replacement and every case in a sampled cluster enters the
    replicate.  Agreement and κ are recomputed inside each replicate; degenerate κ
    replicates are counted and excluded from the κ percentile interval rather than repaired.
    """
    left_labels, right_labels, order = require_independent_readers(left, right)
    if type(case_clusters) is not dict or set(case_clusters) != set(order):
        raise ValueError("case_clusters must cover exactly the audited cases")
    if not all(_exact_str(value) and value for value in case_clusters.values()):
        raise ValueError("case cluster ids are nonempty exact strings")
    if not _exact_int(resamples) or resamples <= 0:
        raise ValueError("audit bootstrap resamples are a positive exact integer")
    if not _exact_int(seed):
        raise ValueError("audit bootstrap seed is an exact integer")

    left_vector = [left_labels[case_id] for case_id in order]
    right_vector = [right_labels[case_id] for case_id in order]
    agreements = [a == b for a, b in zip(left_vector, right_vector, strict=True)]
    confusion: dict[str, dict[str, int]] = {}
    for a, b in zip(left_vector, right_vector, strict=True):
        confusion.setdefault(a, {})[b] = confusion.setdefault(a, {}).get(b, 0) + 1

    clusters = [case_clusters[case_id] for case_id in order]
    keys, grouped = _cluster_indices(clusters)
    rng = random.Random(seed)
    agreement_draws = []
    kappa_draws = []
    degenerate_kappa = 0
    for _ in range(resamples):
        sampled_keys = [rng.randrange(len(keys)) for _ in keys]
        indices = [index for key_index in sampled_keys for index in grouped[keys[key_index]]]
        sampled_left = [left_vector[index] for index in indices]
        sampled_right = [right_vector[index] for index in indices]
        agreement_draws.append(
            sum(a == b for a, b in zip(sampled_left, sampled_right, strict=True))
            / len(sampled_left)
        )
        replicated_kappa = cohens_kappa(sampled_left, sampled_right)
        if replicated_kappa is None:
            degenerate_kappa += 1
        else:
            kappa_draws.append(replicated_kappa)
    agreement_draws.sort()
    kappa_draws.sort()
    return {
        "agreement": {
            "agree": sum(agreements),
            "bootstrap95": {
                "hi": _quantile(agreement_draws, 0.975),
                "lo": _quantile(agreement_draws, 0.025),
                "resamples": resamples,
                "seed": seed,
            },
            "cases": len(order),
            "rate": sum(agreements) / len(order),
        },
        "confusion_left_then_right": confusion,
        "disagreement": {
            "case_ids": [
                case_id for case_id, hit in zip(order, agreements, strict=True) if not hit
            ],
            "cases": len(order) - sum(agreements),
            "rate": (len(order) - sum(agreements)) / len(order),
        },
        "kappa": {
            "bootstrap95": (
                {
                    "degenerate_resamples": degenerate_kappa,
                    "hi": _quantile(kappa_draws, 0.975),
                    "lo": _quantile(kappa_draws, 0.025),
                    "resamples": resamples,
                    "seed": seed,
                }
                if kappa_draws
                else {
                    "degenerate_resamples": degenerate_kappa,
                    "hi": None,
                    "lo": None,
                    "resamples": resamples,
                    "seed": seed,
                }
            ),
            "value": cohens_kappa(left_vector, right_vector),
        },
        "readers": sorted([left["reader"], right["reader"]]),
    }
