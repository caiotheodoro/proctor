"""Write docs/DECISIONS-INDEX.md from decision headings.

--check compares byte for byte and writes nothing.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "DECISIONS.md"
OUT = ROOT / "docs" / "DECISIONS-INDEX.md"
HEAD = re.compile(r"^## (\d{4}-\d{2}-\d{2}) — (.+)$", re.MULTILINE)
PROTO = re.compile(r"[Pp]rotocol (\d\.\d)")


def _entries() -> list[tuple[str, str, str]]:
    text = SRC.read_text()
    matches = list(HEAD.finditer(text))
    out = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        out.append((match.group(1), match.group(2).strip(), text[match.end() : end]))
    return out


def _clip(text: str, limit: int = 80) -> str:
    clean = " ".join(text.strip().split()).replace("|", "\\|")
    if len(clean) <= limit:
        return clean
    cut = clean[: limit - 1].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + "…"


def _supersedes(title: str, body: str) -> str:
    explicit = re.search(r"\*\*Supersedes?:\*\*\s*([^\n]+)", body, re.IGNORECASE)
    if explicit:
        return _clip(explicit.group(1))
    corrective = re.search(r"\*\*Corrects and supersedes:\*\*\s*([^\n]+)", body, re.IGNORECASE)
    if corrective:
        return _clip(corrective.group(1))
    return "corrective" if title.startswith("Corrective") else ""


def render() -> str:
    rows = [
        "# Decision index",
        "",
        "Generated from `docs/DECISIONS.md` by `scripts/decisions_index.py`. Do not edit.",
        "",
        "Read the rows oldest first. `corrective` in the final column means the row amends an "
        "earlier decision but its text does not name that decision in a machine-readable "
        "`Supersedes` line; open the dated entry before relying on it.",
        "",
        "| # | Date | Protocol | Decision | Supersedes |",
        "|---|---|---|---|---|",
    ]
    for n, (date, title, body) in enumerate(_entries(), start=1):
        proto = PROTO.search(title)
        clean = title.replace("|", "\\|")
        protocol = proto.group(1) if proto else "1.0"
        rows.append(f"| {n} | {date} | {protocol} | {clean} | {_supersedes(title, body)} |")
    return "\n".join(rows) + "\n"


def main() -> int:
    want = render()
    if "--check" in sys.argv[1:]:
        if not OUT.is_file() or OUT.read_text() != want:
            print("docs/DECISIONS-INDEX.md does not regenerate", file=sys.stderr)
            return 1
        print("docs/DECISIONS-INDEX.md regenerates")
        return 0
    OUT.write_text(want)
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
