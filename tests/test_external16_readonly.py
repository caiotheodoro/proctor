"""The protocol-1.6 read-only boundary is mechanical, not prose."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import check_external16_readonly as check
import pytest

ROOT = Path(__file__).resolve().parents[1]


def copy_surface(tmp_path: Path) -> Path:
    for relative in check.PINNED_SHA256:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    return tmp_path


def failures(root: Path) -> list[str]:
    with pytest.raises(check.ReadOnlyValidationError) as caught:
        check.validate_surface(root)
    return caught.value.failures


def test_committed_external16_surface_is_read_only_and_writes_nothing() -> None:
    before = sorted(
        path.relative_to(ROOT).as_posix() for path in (ROOT / "evidence/external16").iterdir()
    )
    summary = check.validate_surface(ROOT)
    after = sorted(
        path.relative_to(ROOT).as_posix() for path in (ROOT / "evidence/external16").iterdir()
    )
    assert summary == {
        "external16": "read-only",
        "verdict": "FEASIBLE",
        "measurement_evidence": False,
        "final_card": False,
        "cache_opened": False,
        "network": False,
        "inference": False,
        "writes": False,
    }
    assert (
        before
        == after
        == [
            "evidence/external16/FEASIBILITY.json",
            "evidence/external16/SOURCES.json",
        ]
    )


def test_make_validate_and_ci_wire_the_read_only_gate() -> None:
    makefile = (ROOT / "Makefile").read_text()
    validate_block = makefile.split("validate: ## Exit condition.", 1)[1].split("\n\n", 1)[0]
    assert "$(MAKE) external16-check" in validate_block
    assert "external16-check:" in makefile
    workflow = (ROOT / ".github/workflows/validate.yml").read_text()
    assert "run: make validate" in workflow
    assert "protocol-1.6 read-only boundary" in workflow


def test_a_mutated_frozen_protocol_byte_fails(tmp_path: Path) -> None:
    copy_surface(tmp_path)
    protocol = tmp_path / check.PROTOCOL_PATH
    protocol.write_bytes(protocol.read_bytes() + b"\n")
    assert any("PRE-REGISTRATION-1.6.md" in failure for failure in failures(tmp_path))


def test_a_mutated_stage0_artifact_byte_fails(tmp_path: Path) -> None:
    copy_surface(tmp_path)
    artifact = tmp_path / check.FEASIBILITY_PATH
    artifact.write_bytes(artifact.read_bytes().replace(b"1980", b"1981", 1))
    got = failures(tmp_path)
    assert any("FEASIBILITY.json" in failure for failure in got)
    assert any("census.records" in failure for failure in got)


def test_foreign_evidence_files_or_directories_fail_closed(tmp_path: Path) -> None:
    copy_surface(tmp_path)
    foreign = tmp_path / "evidence/external16/decode_tasks.jsonl"
    foreign.write_text("{}\n")
    assert any("exactly SOURCES.json and FEASIBILITY.json" in f for f in failures(tmp_path))

    tmp_path = tmp_path.parent / f"{tmp_path.name}-dir"
    copy_surface(tmp_path)
    (tmp_path / "evidence/external16/prompts").mkdir()
    assert any("foreign non-file entry" in failure for failure in failures(tmp_path))


def test_a_final_card_breaks_the_stage0_only_boundary(tmp_path: Path) -> None:
    copy_surface(tmp_path)
    (tmp_path / check.FINAL_CARD_PATH).write_text("{}\n")
    assert any("no final protocol-1.6 measurement" in failure for failure in failures(tmp_path))


def test_row_level_or_outcome_bearing_keys_are_rejected(tmp_path: Path) -> None:
    copy_surface(tmp_path)
    artifact_path = tmp_path / check.FEASIBILITY_PATH
    artifact = json.loads(artifact_path.read_text())
    artifact["census"]["record_id"] = "gpt-4o-airline|task=0|trial=0|ord=000000"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    got = failures(tmp_path)
    assert any("row-level or outcome-bearing key" in failure for failure in got)
    assert any("record identifier shape" in failure for failure in got)


def test_a_terminal_measurement_status_is_not_stage0_permission(tmp_path: Path) -> None:
    copy_surface(tmp_path)
    artifact_path = tmp_path / check.FEASIBILITY_PATH
    artifact = json.loads(artifact_path.read_text())
    artifact["status"] = "COMPLETE"
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    got = failures(tmp_path)
    assert any("status is not null" in failure for failure in got)
    assert any("final measurement terminal state" in failure for failure in got)


def test_nonstrict_or_duplicate_key_json_is_rejected(tmp_path: Path) -> None:
    copy_surface(tmp_path)
    artifact_path = tmp_path / check.FEASIBILITY_PATH
    artifact_path.write_text('{"verdict": NaN, "verdict": "FEASIBLE"}\n')
    assert any("unreadable strict JSON" in failure for failure in failures(tmp_path))


def test_unknown_nested_outcome_fields_fail_the_aggregate_key_set(tmp_path: Path) -> None:
    copy_surface(tmp_path)
    artifact_path = tmp_path / check.FEASIBILITY_PATH
    artifact = json.loads(artifact_path.read_text())
    artifact["census"]["outcome_distribution"] = {"0": 1, "1": 1}
    artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    assert any("census block key set" in failure for failure in failures(tmp_path))
