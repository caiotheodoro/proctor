# Brand

The README art. Ink only, no accent hue. Both files of a pair share every path; only the tones change.

## Palette

| Role | On light `#ffffff` | On dark `#0d1117` |
|---|---|---|
| Loud: mark, tag outlines, policy names, protocol bars and their text | `#111111` | `#fffff5` |
| Mass: tag fill, figure hairlines | `#d9d8cb` | `#2f3742` |
| Mid: post hoc bars | `#b9b8ab` | `#4d5662` |
| Muted: strings, the empty hole, the hero note and values, post hoc text | `#666660` | `#9a9a90` |

## Mark

A price tag, because every call carries a price. One filled pentagon with one punched hole. No letters.

- Canvas `0 0 58 58`. Outline `(28,0) (58,0) (58,30) (30,58) (0,28)`.
- The apex is a right angle at the top right, so both chamfers lie on the canvas edge and the body runs at 45 degrees.
- Hole: centre `(43,15)`, radius 6, cut with the even-odd fill rule.
- `docs/assets/mark-light.svg` and `docs/assets/mark-dark.svg` hold the same path with the ink swapped.

## Hero

The mark's tag, upright, threaded on a string by its hole, with two clipped corners in place of the apex so a tag with almost no body still reads as a tag. Two strings, one row per arm, each with the six violation cells in contract order, so a column is one cell. A tag's body is as long as that arm's enforce loss on one task of the cell: one unit per point of loss, measured from the shoulder. `flag_everything` hangs six long tags; `schema_only` hangs six stubs, and the one whose loss is zero has no body at all.

- The lengths are `results.post_hoc.per_cell_losses` in `MEASUREMENT_CARD.json`, enforce profile: 130, 85, 180, 160, 85, 70 against 5, 2, 0, 5, 2, 5. The clean cell is left out because its `flag_everything` loss takes three values.
- Canvas `0 0 880 320`. Tag width 56, pitch 108, strings at y 66 and 288, head 12 high with corners clipped by 8, hole radius 4. One stroke weight: 2 on light, 1.8 on dark.
- Four labels in one size, lowercase Satoshi Medium outlined to paths: the arm names loud at the left of their strings; the note muted above the tags, saying what a length and a column are; and, as a scale by example, the `schema_break` pair written as the card writes it, `180.0` and `0.0`, muted and right-aligned beside the longest tag and its stub. The font file is not in this repository.
- No build step. `docs/assets/hero-light.svg` and `docs/assets/hero-dark.svg` are drawn by hand from the card; redraw both if those card values change.

## Figure

`scripts/make_readme_figure.py` reads `MEASUREMENT_CARD.json` and writes `docs/assets/fig-loss-light.svg` and `docs/assets/fig-loss-dark.svg`. It types no number and rounds nothing. Loud bars are protocol arms, mid bars with muted text are post hoc arms, both panels share one scale, and the figures sit right-aligned in one column. Run it again when the card changes:

    python3 scripts/make_readme_figure.py

## Widths in the README

`tests/test_claims.py` requires every number in `README.md` outside a URL to exist in `MEASUREMENT_CARD.json`, and that includes HTML attributes. The image widths are therefore 84, 1000 and 720, three values the card holds. A width the card lacks, such as 72 or 880, fails the test. The same rule keeps digits out of headings, `<summary>` lines and alt text.
