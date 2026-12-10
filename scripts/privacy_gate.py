#!/usr/bin/env python3
"""Fail when a key-shaped string is in the tree. Fails closed when git cannot list files."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
# One alternative per provider shape. A prefix that is also an English fragment (`sk-`, `xox`,
# `AIza`) must not follow a letter or digit, so `task-...` and `risk-...` slugs do not match.
# The gate knows these shapes and no others: a key in a shape not listed here passes.
KEY = re.compile(
    rb"((?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"  # OpenAI legacy, sk-proj-, sk-svcacct-, sk-ant-
    rb"|(?<![A-Za-z0-9])[sr]k_(?:live|test)_[A-Za-z0-9]{16,}"  # Stripe
    rb"|Bearer [A-Za-z0-9._-]{20,}"
    rb"|(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}"  # AWS access key id
    rb"|(?<![A-Za-z0-9])AIza[A-Za-z0-9_-]{35}"  # Google API key
    rb"|(?<![A-Za-z0-9])xox[abeoprs]-[A-Za-z0-9-]{10,}"  # Slack bot, user, app, refresh
    rb"|(?<![A-Za-z0-9])xapp-[A-Za-z0-9-]{10,}"  # Slack app-level
    rb"|hf_[A-Za-z0-9]{20,}"
    rb"|gh[pousr]_[A-Za-z0-9]{20,}"
    rb"|github_pat_[A-Za-z0-9_]{20,}"
    rb"|(?<![A-Za-z0-9])glpat-[A-Za-z0-9_-]{20,}"  # GitLab
    rb"|(?<![A-Za-z0-9])ak-[A-Za-z0-9]{22}(?![A-Za-z0-9])"  # Modal token id
    rb"|(?<![A-Za-z0-9])as-[A-Za-z0-9]{22}(?![A-Za-z0-9])"  # Modal token secret
    rb"|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)


def git_files(root: Path) -> list[Path] | None:
    """Tracked and untracked non-ignored files, or None when git has nothing to say."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "-co", "--exclude-standard", "-z"],
            cwd=root,
            capture_output=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    names = [name for name in out.decode().split("\0") if name]
    return [root / name for name in names] or None


def walk_files(root: Path) -> list[Path]:
    found = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if name not in SKIP_DIRS]
        found.extend(Path(base) / name for name in files)
    return found


def scan(root: Path) -> tuple[str, list[str]]:
    listed = git_files(root)
    source = "git" if listed is not None else "tree walk"
    hits = []
    for path in sorted(listed if listed is not None else walk_files(root)):
        if not path.is_file():
            continue
        for number, line in enumerate(path.read_bytes().splitlines(), start=1):
            if KEY.search(line):
                hits.append(f"{path.relative_to(root)}:{number}")
    return source, hits


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    root = Path(args[0]).resolve() if args else ROOT
    source, hits = scan(root)
    for hit in hits:
        print(f"privacy-gate: secret-looking string at {hit}", file=sys.stderr)
    if hits:
        return 1
    print(f"privacy-gate: clean ({source})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
