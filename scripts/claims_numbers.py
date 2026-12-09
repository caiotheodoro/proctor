"""Shared measurement-number extraction for README and Hub-card gates."""

from __future__ import annotations

import re

NUMBER = re.compile(r"\d+(?:\.\d+)?")
URL = re.compile(r"https?://\S+")
TAG = re.compile(r"\bv\d+\.\d+\.\d+\b")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def measurement_numbers(text: str) -> set[str]:
    """Numeric strings, excluding digits inside URLs and semantic-version tags."""
    return set(NUMBER.findall(ISO_DATE.sub(" ", TAG.sub(" ", URL.sub(" ", text)))))
