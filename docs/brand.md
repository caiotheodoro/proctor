# Brand

The README art. Ink only, no accent hue.

## Palette

| Role | On light `#ffffff` | On dark `#0d1117` |
|---|---|---|
| Ink: mark, tags, protocol bars, text | `#111111` | `#fffff5` |
| Muted: strings, knots, labels, post hoc bars | `#666660` | `#9a9a90` |

## Mark

A price tag, because every call carries a price. One filled pentagon with one punched hole. No letters.

- Canvas `0 0 58 58`. Outline `(28,0) (58,0) (58,30) (30,58) (0,28)`.
- The apex is a right angle at the top right, so both chamfers lie on the canvas edge and the body runs at 45 degrees.
- Hole: centre `(43,15)`, radius 6, cut with the even-odd fill rule.
- `docs/assets/mark-light.svg` and `docs/assets/mark-dark.svg` hold the same path with the ink swapped.

## Hero

The same tag, upright, hung by its hole on a string. One trace of eight calls is read by two arms: a tag on every call on the left, one tag and seven empty knots on the right.

- Canvas `0 0 1200 400`. Tag width 48, pitch 62, string at y 72, hole radius 7.
- Tag length is `22 + 48 * price` for prices 5, 2 and 1, the severity weights. It is an illustration, not a plot of a result.
- The two labels are lowercase Satoshi Medium outlined to paths. The font file is not in this repository.

## Figure

`scripts/make_readme_figure.py` reads `MEASUREMENT_CARD.json` and writes `docs/assets/fig-loss-light.svg` and `docs/assets/fig-loss-dark.svg`. It types no number and rounds nothing. Ink bars are protocol arms, muted bars are post hoc arms, and both panels share one scale. Run it again when the card changes:

    python3 scripts/make_readme_figure.py

## Widths in the README

`tests/test_claims.py` requires every number in `README.md` outside a URL to exist in `MEASUREMENT_CARD.json`, and that includes HTML attributes. The image widths are therefore 84, 1000 and 720, three values the card holds. A width the card lacks, such as 72 or 880, fails the test. The same rule keeps digits out of headings, `<summary>` lines and alt text.
