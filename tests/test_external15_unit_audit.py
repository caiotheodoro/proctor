"""Focused tests for the protocol-1.5 post-hoc unit-integrity audit."""

import json
import shutil
from pathlib import Path

from proctor_eval.external15_spec import EVIDENCE
from proctor_eval.external15_unit_audit import audit_path, build, corrected_frame
from proctor_eval.protocol_common import card_bytes
from proctor_forge.external15 import legacy_unit_audit

EVAL = EVIDENCE / "eval"
EXPECTED_AFFECTED = [
    "live_simple_32-9-0",
    "live_simple_96-57-0",
    "live_simple_97-57-1",
    "live_simple_122-78-0",
]


def _rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (EVAL / name).read_text().splitlines()]


def test_unit_audit_regenerates_byte_for_byte_and_discloses_only_cheap_counts() -> None:
    audit = build()
    assert audit_path().read_bytes() == card_bytes(audit)
    assert audit["affected_item_ids"] == EXPECTED_AFFECTED
    assert audit["frozen"]["cluster_count"] == 369
    assert audit["corrected"]["cluster_count"] == 366
    assert audit["reassigned_trace_row_count"] == 28
    assert audit["input_sha256"] == {
        "decode_tasks": "5d54abe381b0f8504853b89fc895df1d066e15dff93bc76375ef6114a6333b23",
        "dropped": "2bcf8786715d1efddf998bfdf6a866610cd23cf5a58a42e1f18402e465e626ad",
        "items": "f576e4f8e69f3cda2f85bee91a654ec4c4fed4825f3499dc3bf14ac9745ed766",
        "traces": "b62127f9477cc943ebdbb53f235e4d26190a2cc39beaa89f728a3683037e0c87",
    }
    assert set(audit) == {
        "affected_item_ids",
        "corrected",
        "evidence_status",
        "frozen",
        "input_sha256",
        "outcome_rescore",
        "reassigned_trace_row_count",
        "unit_defect",
    }
    assert audit["outcome_rescore"].startswith("unavailable:")
    assert "counterfactual" not in json.dumps(audit).lower()


def test_corrected_frame_changes_only_cluster_id_on_audited_rows() -> None:
    items = _rows("items.jsonl")
    traces = _rows("traces.jsonl")
    dropped = json.loads((EVAL / "dropped.json").read_text())
    corrected = corrected_frame(items, traces, dropped)
    changed_items = []
    for frozen, fixed in zip(items, corrected["items"], strict=True):
        assert {key: value for key, value in frozen.items() if key != "cluster_id"} == {
            key: value for key, value in fixed.items() if key != "cluster_id"
        }
        if frozen["cluster_id"] != fixed["cluster_id"]:
            changed_items.append(frozen["item_id"])
    assert changed_items == EXPECTED_AFFECTED
    changed_trace_rows = 0
    for frozen, fixed in zip(traces, corrected["traces"], strict=True):
        assert {key: value for key, value in frozen.items() if key != "cluster_id"} == {
            key: value for key, value in fixed.items() if key != "cluster_id"
        }
        changed_trace_rows += frozen["cluster_id"] != fixed["cluster_id"]
    assert changed_trace_rows == 28
    assert corrected["dropped"] == dropped


def test_legacy_unit_audit_accepts_exact_defect_and_refuses_foreign_drift(tmp_path: Path) -> None:
    items = _rows("items.jsonl")
    traces = _rows("traces.jsonl")
    dropped = json.loads((EVAL / "dropped.json").read_text())
    corrected = corrected_frame(items, traces, dropped)
    audit = json.loads(audit_path().read_text())
    assert legacy_unit_audit(corrected, EVAL, audit) == []

    frozen_shaped = {"dropped": dropped, "items": items, "traces": traces}
    assert legacy_unit_audit(frozen_shaped, EVAL, audit) != []

    copied = tmp_path / "eval"
    copied.mkdir()
    for name in ("items.jsonl", "traces.jsonl", "dropped.json", "decode_tasks.jsonl"):
        shutil.copyfile(EVAL / name, copied / name)
    lines = (copied / "traces.jsonl").read_text().splitlines()
    row = json.loads(lines[0])
    row["call"]["args"]["foreign_drift"] = True
    lines[0] = json.dumps(row, sort_keys=True)
    (copied / "traces.jsonl").write_text("".join(line + "\n" for line in lines))
    failures = legacy_unit_audit(corrected, copied, audit)
    assert any("frozen evidence hash changed" in failure for failure in failures)


def test_card_disclosure_is_scoped_and_carries_no_corrected_outcome() -> None:
    card = json.loads(Path("EXTERNAL15_CARD.json").read_text())
    block = card["unit_integrity"]
    assert block["affected_item_ids"] == EXPECTED_AFFECTED
    assert block["frozen_cluster_count"] == 369
    assert block["corrected_cluster_count"] == 366
    assert block["reassigned_trace_row_count"] == 28
    assert block["frozen_frame_status"] == "off-unit for the intended registered unit"
    assert block["outcome_rescore"].startswith("unavailable:")
    assert "no corrected outcome is estimated" in block["status"]
    published = card["published"]["unit_integrity"]
    assert published == {
        "corrected_cluster_count": 366,
        "frozen_cluster_count": 369,
        "frozen_frame_off_unit": True,
        "reassigned_trace_row_count": 28,
    }
    assert "corrected_h15" not in json.dumps(card).lower()
    assert "corrected_h16" not in json.dumps(card).lower()
