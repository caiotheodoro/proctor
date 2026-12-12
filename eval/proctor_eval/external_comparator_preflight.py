"""Canonical comparator-evidence custody validation.

The central object is not a stringly typed path: it is a pair of exact repository-rooted
canonical filenames whose complete lexical and physical custody chain validates before any
byte is read or written.  The same validator is used by evidence admission and by the
execution preflight.  It is deliberately conservative; a race-free operating-system custody
proof is not claimed.
"""

from __future__ import annotations

import os
import stat
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from proctor_eval.external_comparator_spec import (
    CANONICAL_EVIDENCE_ROOT,
    EXTERNAL_ARMS,
    ROOT,
    SPLITS,
)


@dataclass(frozen=True)
class CanonicalEvidencePair:
    """The exact canonical pair for one registered arm and split."""

    root: Path
    arm_dir: Path
    predictions: Path
    manifest: Path


def registered_coordinates(arm: str, split: str) -> None:
    """Fail before any frame, tool, filesystem-write, or checker work on foreign coordinates."""
    if arm not in EXTERNAL_ARMS:
        raise KeyError(arm)
    if split not in SPLITS:
        raise ValueError("split must be dev or eval")


def canonical_pair(arm: str, split: str) -> CanonicalEvidencePair:
    registered_coordinates(arm, split)
    arm_dir = CANONICAL_EVIDENCE_ROOT / arm
    return CanonicalEvidencePair(
        root=CANONICAL_EVIDENCE_ROOT,
        arm_dir=arm_dir,
        predictions=arm_dir / f"{split}.predictions.jsonl",
        manifest=arm_dir / f"{split}.manifest.json",
    )


def _canonical_text(path: Path) -> str:
    return os.path.normpath(os.path.abspath(os.fspath(path)))


def _alias_error(parent: Path, expected: str) -> str | None:
    """Whether a sibling is a case/unicode-normalized alias of the exact component."""
    try:
        names = [entry.name for entry in os.scandir(parent)]
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return None
    expected_fold = expected.casefold()
    expected_nfc = unicodedata.normalize("NFC", expected)
    expected_nfkc = unicodedata.normalize("NFKC", expected)
    for name in names:
        if name == expected:
            continue
        if (
            name.casefold() == expected_fold
            or unicodedata.normalize("NFC", name) == expected_nfc
            or unicodedata.normalize("NFKC", name) == expected_nfkc
        ):
            return (
                f"canonical path component {expected!r} has a case/unicode alias sibling {name!r}"
            )
    return None


def _validate_component(path: Path, *, want_file: bool, require_exists: bool) -> list[str]:
    errors: list[str] = []
    parent = path.parent
    alias = _alias_error(parent, path.name) if parent.is_dir() else None
    if alias:
        errors.append(alias)
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        if require_exists:
            errors.append(f"canonical evidence component {path} is absent")
        return errors
    except (NotADirectoryError, PermissionError) as exc:
        errors.append(f"canonical evidence component {path} cannot be inspected: {exc}")
        return errors

    if stat.S_ISLNK(info.st_mode):
        errors.append(f"canonical evidence component {path} is a symlink")
        return errors
    if want_file:
        if not stat.S_ISREG(info.st_mode):
            errors.append(f"canonical evidence component {path} is not a regular file")
        elif info.st_nlink != 1:
            errors.append(f"canonical evidence file {path} has multiple hardlinks")
    elif not stat.S_ISDIR(info.st_mode):
        errors.append(f"canonical evidence component {path} is not a directory")

    try:
        anchor_device = os.stat(ROOT).st_dev
    except OSError as exc:
        errors.append(f"repository root cannot be inspected: {exc}")
    else:
        if info.st_dev != anchor_device:
            errors.append(f"canonical evidence component {path} is on foreign storage")

    lexical = _canonical_text(path)
    physical = os.path.normpath(os.path.realpath(path))
    if physical != lexical:
        errors.append(f"canonical evidence component {path} resolves away from its lexical path")
    return errors


def validate_canonical_root(candidate: Path | None = None) -> list[str]:
    """Validate exact spelling, containment, and every existing root component.

    The candidate must be the canonical constant itself, not merely a path with a canonical-
    looking suffix.  In particular, `evidence/protocol20/../protocol20/external_checker` and
    `/tmp/foreign/evidence/protocol20/external_checker` are lexical rejections.
    """
    if candidate is None:
        candidate = CANONICAL_EVIDENCE_ROOT
    errors: list[str] = []
    raw = os.fspath(candidate)
    canonical = str(CANONICAL_EVIDENCE_ROOT)
    if raw != canonical or _canonical_text(candidate) != canonical:
        errors.append("evidence root is not the exact canonical lexical root")
        return errors
    if not Path(raw).is_relative_to(ROOT):
        errors.append("evidence root escapes the repository root")
    components = [
        ROOT / "evidence",
        ROOT / "evidence" / "protocol20",
        CANONICAL_EVIDENCE_ROOT,
    ]
    for component in components:
        errors.extend(_validate_component(component, want_file=False, require_exists=False))
    if CANONICAL_EVIDENCE_ROOT.exists():
        physical = os.path.normpath(os.path.realpath(CANONICAL_EVIDENCE_ROOT))
        if physical != canonical:
            errors.append("canonical evidence root resolution is not lexical identity")
    return sorted(set(errors))


def validate_canonical_pair(
    arm: str,
    split: str,
    *,
    require_exists: bool,
    candidate_root: Path | None = None,
) -> list[str]:
    """Validate the complete custody chain for one canonical prediction/manifest pair."""
    registered_coordinates(arm, split)
    errors = validate_canonical_root(candidate_root)
    if errors:
        return sorted(set(errors))
    pair = canonical_pair(arm, split)
    chain: list[tuple[Path, bool]] = [
        (pair.root, False),
        (pair.arm_dir, False),
        (pair.predictions, True),
        (pair.manifest, True),
    ]
    for component, want_file in chain:
        errors.extend(
            _validate_component(component, want_file=want_file, require_exists=require_exists)
        )
    for file_path in (pair.predictions, pair.manifest):
        if not file_path.is_relative_to(CANONICAL_EVIDENCE_ROOT):
            errors.append(f"canonical evidence file {file_path} escapes containment")
    return sorted(set(errors))


def validate_output_root(candidate: Path) -> list[str]:
    """Validate a candidate evidence output root using the same canonical root rule."""
    return validate_canonical_root(candidate)
