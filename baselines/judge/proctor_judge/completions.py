"""Raw completions are the unit of evidence. Every model-arm loss is recomputed from them.

One JSON line per task, in split order: `{"completion": <raw text>, "task_id": <id>}`. The raw
text is kept verbatim. Nothing here calls a model or repairs a completion.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import IO

from proctor_eval.score import task_loss

from proctor_judge.judge import parse_completion

PROFILES = ("audit", "enforce")
# The commit of JUDGE_MODEL on the Hub that every load names. docs/DECISIONS.md 2026-12-02.
# It is here, not in the trainer, so the card code can compare a manifest with it: `eval/`
# may import this module and may not import `model/`.
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def write_row(handle: IO[str], task_id: str, completion: str) -> None:
    """Append one row and flush, so a killed run keeps every completion it paid for."""
    handle.write(json.dumps({"completion": completion, "task_id": task_id}) + "\n")
    handle.flush()


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_completions(rows: list, raws: list[str]) -> dict:
    """Per-task losses in both profiles and the parse counts, from raw text and gold labels."""
    losses: dict[str, list[float]] = {profile: [] for profile in PROFILES}
    misses = 0
    nonempty = 0
    for (task, _trace), raw in zip(rows, raws, strict=True):
        pred, missed = parse_completion(raw)
        misses += int(missed)
        nonempty += int(bool(pred))
        for profile in PROFILES:
            losses[profile].append(task_loss(task.violations, pred, profile))
    return {
        "losses": losses,
        "n": len(rows),
        "parse_misses": misses,
        "parsed_nonempty": nonempty,
    }


def read_completions(path: Path, rows: list) -> list[str]:
    """Raw texts from `path`. Raises ValueError unless it holds one row per task, in order."""
    items = [json.loads(line) for line in path.read_text().splitlines() if line]
    want = [task.task_id for task, _trace in rows]
    have = [item.get("task_id") for item in items if isinstance(item, dict)]
    if have != want:
        raise ValueError(f"{path} does not hold one completion per task, in split order")
    raws = [item.get("completion") for item in items]
    if not all(isinstance(raw, str) for raw in raws):
        raise ValueError(f"{path} holds a completion that is not text")
    return raws


def rescore(path: Path, rows: list, sha256: object) -> dict | None:
    """`score_completions` for a saved file, or None when the file is absent or unfit.

    Unfit means: the hash a payload recorded is not the hash of the file, a line is not JSON,
    or the rows are not this split in order.
    """
    if not path.is_file() or sha256 != sha256_of(path):
        return None
    try:
        return score_completions(rows, read_completions(path, rows))
    except (ValueError, AttributeError):
        return None


def mean(values: list[float]) -> float:
    return sum(values) / len(values)
