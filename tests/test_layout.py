"""Structural layout and compare-only CLI checks for the external scorers."""

from __future__ import annotations

from pathlib import Path

import pytest
from proctor_eval import external13, external14, external15

ROOT = Path(__file__).resolve().parents[1]


def test_no_eval_module_exceeds_800_lines() -> None:
    too_long = {
        path.name: len(path.read_text().splitlines())
        for path in (ROOT / "eval" / "proctor_eval").glob("*.py")
        if len(path.read_text().splitlines()) > 800
    }
    assert too_long == {}


def test_check_targets_write_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (external13, external14):
        card = tmp_path / module.CARD.name
        card.write_bytes(b"wrong")
        before = card.stat().st_mtime_ns
        monkeypatch.setattr(module, "CARD", card)
        monkeypatch.setattr(module, "build", lambda: {"test_card": True})
        with pytest.raises(SystemExit) as raised:
            module.main(["check"])
        assert raised.value.code == 1
        assert card.read_bytes() == b"wrong"
        assert card.stat().st_mtime_ns == before

    card = tmp_path / external15.CARD.name
    card.write_bytes(b"wrong")
    before = card.stat().st_mtime_ns
    evidence = tmp_path / "evidence15"
    monkeypatch.setattr(external15, "CARD", card)
    monkeypatch.setattr(external15, "EVIDENCE", evidence)
    monkeypatch.setattr(external15, "build", lambda: {"test_card": True})
    monkeypatch.setattr(external15, "sample", lambda: [])
    monkeypatch.setattr(external15, "audit_cases_bytes", lambda rows: b"")
    with pytest.raises(SystemExit) as raised:
        external15.main(["check"])
    assert raised.value.code == 1
    assert card.read_bytes() == b"wrong"
    assert card.stat().st_mtime_ns == before
    assert not (evidence / "audit" / "cases.jsonl").exists()
