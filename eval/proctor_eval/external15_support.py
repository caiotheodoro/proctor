"""Protocol 1.5 audit, ordering, and claim-shaping helpers."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, cast

from proctor_eval import audit14
from proctor_eval.external13 import (
    Row,
)
from proctor_eval.external15_spec import (
    AUDIT_ROWS,
    AUDIT_SEED,
    PAIR_BASELINES,
    ROUND26_EVIDENCE_STATUS,
)
from proctor_eval.provenance import (
    session_time_order as _session_time_order,
)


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
    first_session_rows = cast(list[dict[str, Any]], first_sessions)
    second_session_rows = cast(list[dict[str, Any]], second_sessions)
    first_endpoints = session_time_endpoints(first_session_rows)
    second_endpoints = session_time_endpoints(second_session_rows)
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
            json.dumps(item["host"], sort_keys=True)
            for item in [*first_session_rows, *second_session_rows]
        }
        heads = {
            str(item[key])
            for item in [*first_session_rows, *second_session_rows]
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
