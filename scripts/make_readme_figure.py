#!/usr/bin/env python3
"""Draw the README figure from `MEASUREMENT_CARD.json`. Standard library only.

    python3 scripts/make_readme_figure.py

Writes `docs/assets/fig-loss-light.svg` and `docs/assets/fig-loss-dark.svg`. Every printed
figure is the card's own two-place value, taken from `results.published` and
`results.post_hoc.published`; nothing is typed here and nothing is rounded again. Bars in
both panels share one scale, so a bar's length is comparable across the two profiles.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "MEASUREMENT_CARD.json"
OUT = ROOT / "docs" / "assets"

# Ink and muted for each ground. Protocol arms are ink; post hoc arms are muted.
THEMES = {"light": ("#111111", "#666660"), "dark": ("#fffff5", "#9a9a90")}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"

# (label, block, key stem, post hoc). The block is `published` or `post_hoc.published`.
ARMS = [
    ("flag_everything", "published", "flag", False),
    ("flag_nothing", "post_hoc", "flag_nothing", True),
    ("judge", "published", "judge", False),
    ("trained arm", "published", "trained", False),
    ("schema_only", "published", "schema", False),
    ("train_lookup", "post_hoc", "train_lookup", True),
]
PANELS = [
    ("enforce", "a false block is expensive"),
    ("audit", "a missed call is expensive"),
]

WIDTH = 640
BAR_X = 214
BAR_MAX = 350
ROW = 31
BAR_H = 15
SIZE = 18


def rows(card: dict, profile: str) -> list[tuple[str, float, bool]]:
    """The arms that carry a figure on this profile, in the fixed order above."""
    blocks = {
        "published": card["results"]["published"],
        "post_hoc": card["results"]["post_hoc"]["published"],
    }
    found = []
    for label, block, stem, post_hoc in ARMS:
        value = blocks[block].get(f"{stem}_{profile}")
        if value is not None:
            found.append((label, value, post_hoc))
    return found


def render(card: dict, theme: str) -> str:
    ink, muted = THEMES[theme]
    panels = [(name, note, rows(card, name)) for name, note in PANELS]
    top = max(value for _, _, found in panels for _, value, _ in found)
    parts = []
    y = 0
    for name, note, found in panels:
        y += 24
        parts.append(
            f'<text x="0" y="{y}" fill="{ink}" font-weight="600">{name}'
            f'<tspan fill="{muted}" font-weight="400">: {note}</tspan></text>'
        )
        y += 12
        first = y
        for label, value, post_hoc in found:
            fill = muted if post_hoc else ink
            width = round(BAR_MAX * value / top, 2)
            base = y + ROW // 2 + 6
            tag = f'<tspan fill="{muted}"> post hoc</tspan>' if post_hoc else ""
            parts.append(f'<text x="0" y="{base}" fill="{ink}">{label}{tag}</text>')
            parts.append(
                f'<rect x="{BAR_X}" y="{y + (ROW - BAR_H) // 2}" width="{width}" '
                f'height="{BAR_H}" fill="{fill}"/>'
            )
            parts.append(
                f'<text x="{round(BAR_X + width + 8, 2)}" y="{base}" fill="{fill}">{value}</text>'
            )
            y += ROW
        parts.append(
            f'<rect x="{BAR_X - 1}" y="{first}" width="1" height="{y - first}" fill="{muted}"/>'
        )
        y += 14
    height = y - 6
    title = "Expected loss by arm on the test split, under the enforce and audit cost profiles"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" role="img" '
        f'font-family="{FONT}" font-size="{SIZE}">\n<title>{title}</title>\n'
        + "\n".join(parts)
        + "\n</svg>\n"
    )


def main() -> int:
    card = json.loads(CARD.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        path = OUT / f"fig-loss-{theme}.svg"
        path.write_text(render(card, theme))
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
