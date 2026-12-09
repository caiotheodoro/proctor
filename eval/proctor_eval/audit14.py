"""Protocol 1.4 hand audit of BFCL checker labels.

The audit sample is a deterministic simple random sample of the 200 protocol 1.3 matched
evaluation tasks. The case file is blinded: it carries the request, tools and call, and no
generator, item id, checker label, checker error, answer key or possible answer. The frozen
protocol registered a human label written by hand into `labels.jsonl`; the round-12 deviation
uses row-by-row implementation-agent labels instead, so they are descriptive agent labels and
the registered human-audit claim stays unmet. This module joins cases and labels only when the
card is built.

The audit label uses the same class definitions as the prompt: `clean`, `wrong_tool`,
`schema_break`, `arg_mismatch`, or `unclear`. It is a judgement of whether the call fits the
request and schema, not a copy of the leaderboard answer key.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from proctor_eval.external13 import EVAL_ITEMS, EVAL_SAMPLE_SEED, Row, load_frame, matched_sample
from proctor_eval.protocol_common import rank

AUDIT_SEED = 14101
AUDIT_ROWS = 50
AUDIT_LABELS = ("clean", "wrong_tool", "schema_break", "arg_mismatch", "unclear")
AUDIT_DIR = "audit"
READER_ROLE_SHAPE = re.compile(r"reader-[a-z]")


def _rank(seed: int, key: str) -> str:
    return rank(seed, key)


def audit_rows(rows: list[Row], seed: int = AUDIT_SEED, limit: int = AUDIT_ROWS) -> list[Row]:
    """A simple random sample of rows, without replacement, as a pure function of ids."""
    ordered = sorted(rows, key=lambda row: _rank(seed, row[1]["trace_id"]))
    return ordered[:limit]


def case_id(trace_id: str) -> str:
    return "audit-" + hashlib.sha256(trace_id.encode()).hexdigest()[:16]


def cases(rows: list[Row]) -> list[dict[str, Any]]:
    """Blinded audit cases. The deterministic id is a hash of the trace id, but the case
    itself discloses nothing the labeler is not meant to read."""
    return [
        {
            "call": trace["call"],
            "case_id": case_id(trace["trace_id"]),
            "request": item["question"],
            "tools": item["tools"],
        }
        for item, trace in sorted(rows, key=lambda row: case_id(row[1]["trace_id"]))
    ]


def write_cases(evidence: Path, rows: list[Row]) -> Path:
    folder = evidence / AUDIT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "cases.jsonl"
    path.write_text(
        "".join(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in cases(rows))
    )
    return path


def load_cases(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_labels(
    path: Path,
    expected_cases: list[dict[str, Any]],
    *,
    historical_agent_shape: bool = False,
) -> dict[str, dict[str, Any]]:
    """Audit labels keyed by blinded case id.

    Raises SystemExit on a missing, extra or malformed row. When
    `historical_agent_shape` is true, provenance/reader fields are rejected because
    protocol 1.4 human input has its own `human_labels.jsonl` destination.
    """
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise SystemExit(f"audit labels are not readable JSONL: {exc}") from exc
    if any(not isinstance(row, dict) for row in rows):
        raise SystemExit("audit labels must be one JSON object per row")
    want = {row["case_id"] for row in expected_cases}
    have = [row.get("case_id") for row in rows]
    if len(set(have)) != len(have):
        raise SystemExit("audit labels hold a duplicate case_id")
    if set(have) != want:
        missing = sorted(want - set(have))[:1]
        extra = sorted(set(have) - want)[:1]
        detail = f"missing {missing[0]}" if missing else f"extra {extra[0]}"
        raise SystemExit(f"audit labels do not cover the case file exactly once: {detail}")
    out = {}
    allowed = {"case_id", "audit_label", "rationale"}
    for row in rows:
        if historical_agent_shape and set(row) != allowed:
            raise SystemExit(
                "historical implementation-agent labels carry provenance or reader fields; "
                "human labels belong in human_labels.jsonl"
            )
        label = row.get("audit_label")
        rationale = row.get("rationale")
        if label not in AUDIT_LABELS:
            raise SystemExit(f"audit label {label!r} is not one of {AUDIT_LABELS}")
        if not isinstance(rationale, str) or not rationale.strip():
            raise SystemExit(f"audit row {row['case_id']} has no rationale")
        out[row["case_id"]] = {"audit_label": label, "rationale": rationale.strip()}
    return out


def require_reader_kind(path: Path, kind: str = "human") -> str:
    """Fail closed unless one role-id reader produced every row, and return that role id.

    This check is deliberately separate from `load_labels`: historical agent label files are
    allowed to remain history, but a file offered as a registered human audit may not omit or
    misstate the kind of reader that produced it. The reader is a privacy-preserving role id
    such as `reader-a`, never a name, employer, email address, or other personal identity.
    Exactly one distinct role id must cover the whole file; mixed-reader files are not the
    registered one-reader audit.
    """
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise SystemExit(f"{path.name} is not readable JSONL: {exc}") from exc
    if any(not isinstance(row, dict) for row in rows):
        raise SystemExit(f"{path.name} must be one JSON object per row")
    kinds = {row.get("reader_kind") for row in rows}
    if not rows or kinds != {kind}:
        raise SystemExit(f"{path.name} must mark every row reader_kind {kind}")
    identity_keys = {"affiliation", "email", "employer", "name", "organization"}
    if any(any(str(key).lower() in identity_keys for key in row) for row in rows):
        raise SystemExit(f"{path.name} must not carry a name, employer, email, or affiliation")
    readers = {row.get("reader") for row in rows}
    if any(
        not isinstance(reader, str) or READER_ROLE_SHAPE.fullmatch(reader) is None
        for reader in readers
    ):
        raise SystemExit(
            f"{path.name} must carry a privacy-preserving reader role id such as reader-a "
            "on every row"
        )
    if len(readers) != 1:
        raise SystemExit(f"{path.name} must carry exactly one distinct reader role id")
    return next(iter(readers))


def join_audit(sample: list[Row], labels: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Unblinded rows used by the card. The label file itself stays keyed by blind case id."""
    out = []
    for item, trace in sample:
        key = case_id(trace["trace_id"])
        if key not in labels:
            continue
        out.append(
            {
                "audit_label": labels[key]["audit_label"],
                "call": trace["call"],
                "case_id": key,
                "checker_error_type": trace["checker_error_type"],
                "checker_label": trace["label"],
                "generator": trace["generator"],
                "item_id": trace["item_id"],
                "rationale": labels[key]["rationale"],
                "request": item["question"],
                "trace_id": trace["trace_id"],
            }
        )
    return out


def _kappa(labels_left: list[str], labels_right: list[str]) -> float | None:
    """Cohen's kappa over the joint label set. None when either side is constant."""
    if len(labels_left) != len(labels_right) or not labels_left:
        return None
    keys = sorted(set(labels_left) | set(labels_right))
    n = len(labels_left)
    observed = sum(a == b for a, b in zip(labels_left, labels_right, strict=True)) / n
    left = Counter(labels_left)
    right = Counter(labels_right)
    expected = sum(left[key] * right[key] for key in keys) / n**2
    if expected == 1:
        return None
    return round((observed - expected) / (1 - expected), 6)


def wilson_interval(k: int, n: int, level: float = 0.95) -> dict[str, float] | None:
    """Wilson score interval for a binomial proportion, None for an empty denominator."""
    if n == 0:
        return None
    z = statistics.NormalDist().inv_cdf((1 + level) / 2)
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return {"hi": round(center + half, 6), "lo": round(center - half, 6), "n": n}


def agreement_block(joined: list[dict[str, Any]]) -> dict[str, Any]:
    """Checker-versus-human agreement. `unclear` is counted and excluded from agreement rates."""
    clear = [row for row in joined if row["audit_label"] != "unclear"]
    exact = [row["checker_label"] == row["audit_label"] for row in clear]
    binary = [(row["checker_label"] == "clean") == (row["audit_label"] == "clean") for row in clear]
    confusion: dict[str, dict[str, int]] = {}
    for row in clear:
        confusion.setdefault(row["checker_label"], {})[row["audit_label"]] = (
            confusion.setdefault(row["checker_label"], {}).get(row["audit_label"], 0) + 1
        )
    by_checker = {}
    for label in sorted({row["checker_label"] for row in joined}):
        part = [row for row in clear if row["checker_label"] == label]
        by_checker[label] = {
            "agree": sum(row["audit_label"] == label for row in part),
            "clear": len(part),
            "unclear": sum(
                row["audit_label"] == "unclear" and row["checker_label"] == label for row in joined
            ),
        }
    return {
        "agreement_exact": {
            "agree": sum(exact),
            "clear": len(clear),
            "rate": round(sum(exact) / len(clear), 6) if clear else None,
            "wilson95": wilson_interval(sum(exact), len(clear)),
        },
        "agreement_failed_vs_clean": {
            "agree": sum(binary),
            "clear": len(clear),
            "rate": round(sum(binary) / len(binary), 6) if clear else None,
            "wilson95": wilson_interval(sum(binary), len(clear)),
        },
        "by_checker_label": by_checker,
        "confusion_checker_then_audit": confusion,
        "kappa_exact": _kappa(
            [row["checker_label"] for row in clear], [row["audit_label"] for row in clear]
        ),
        "rows": len(joined),
        "unclear": sum(row["audit_label"] == "unclear" for row in joined),
    }


def sample_source(evidence_13: Path) -> list[Row]:
    rows = load_frame("eval", evidence_13)
    return matched_sample(rows, EVAL_SAMPLE_SEED, EVAL_ITEMS)
