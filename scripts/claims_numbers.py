"""Shared measurement-number extraction for README and Hub-card gates."""

from __future__ import annotations

import re

NUMBER = re.compile(r"\d+(?:\.\d+)?")
URL = re.compile(r"https?://\S+")
TAG = re.compile(r"\bv\d+\.\d+\.\d+\b")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def _masked(text: str) -> str:
    """Mask non-measurement digits without moving the remaining measurement spans."""
    masked = text
    for pattern in (URL, TAG, ISO_DATE):
        masked = re.sub(pattern, lambda match: " " * len(match.group(0)), masked)
    return masked


def measurement_numbers(text: str) -> set[str]:
    """Numeric strings, excluding digits inside URLs, dates and semantic-version tags."""
    return set(NUMBER.findall(_masked(text)))


def measurement_spans(text: str) -> list[tuple[int, int, str]]:
    """Every numeric token with its span, preserving a real negative sign.

    Identifier hyphens are not signs: `seed-11` yields `11`, while `[-114.85, ...]`
    yields `-114.85`. Digits embedded in model, protocol and hypothesis identifiers are
    still extracted: the Hub gate must bind them rather than treat identifier text as a
    hiding place.
    """
    masked = _masked(text)
    spans = []
    for match in NUMBER.finditer(masked):
        start, end = match.span()
        token = match.group(0)
        if start > 0 and masked[start - 1] == "-":
            before = masked[start - 2] if start > 1 else " "
            if not before.isalnum():
                start -= 1
                token = "-" + token
        spans.append((start, end, token))
    return spans
