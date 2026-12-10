"""The append-only decision log has a generated stranger-readable index."""

import re
from pathlib import Path

import decisions_index

ROOT = Path(__file__).resolve().parents[1]


def test_index_regenerates() -> None:
    assert decisions_index.render() == (ROOT / "docs" / "DECISIONS-INDEX.md").read_text()


def test_index_has_one_row_per_entry() -> None:
    source = (ROOT / "docs" / "DECISIONS.md").read_text()
    entries = len(re.findall(r"^## 20", source, flags=re.MULTILINE))
    rows = len(re.findall(r"^\| \d+ \| 20", decisions_index.render(), flags=re.MULTILINE))
    assert rows == entries


def test_protocol14_human_audit_deviation_entry_exists() -> None:
    """Issue #23 requires the git-order deviation entry to precede any human labels."""
    source = (ROOT / "docs" / "DECISIONS.md").read_text()
    headings = re.findall(r"^## (20\d\d-\d\d-\d\d) — (.+)$", source, flags=re.MULTILINE)
    matches = [date for date, title in headings if "Protocol 1.4 human audit" in title]
    assert matches, "decision log lacks the Protocol 1.4 human audit deviation entry"
    labels = ROOT / "evidence" / "external14" / "audit" / "human_labels.jsonl"
    assert not labels.exists(), "no human label file may exist in this lane"
