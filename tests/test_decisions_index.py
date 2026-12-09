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
