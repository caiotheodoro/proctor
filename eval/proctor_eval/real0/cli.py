"""Command line interface for the synthetic REAL-0 harness."""

from __future__ import annotations

import argparse
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

from proctor_eval.real0.artifacts import ArtifactRejection, load_artifact
from proctor_eval.real0.canaries import generate_corpus
from proctor_eval.real0.harness import run_readiness


def build(corpus: Path, out: Path) -> None:
    generate_corpus(corpus)
    run_readiness(corpus, out)


def _tree_snapshot(root: Path, prefix: str) -> dict[str, tuple[str, int, Any]]:
    """Snapshot object type, permission bits, and bytes without following links."""

    result: dict[str, tuple[str, int, Any]] = {}
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            children = sorted(entries, key=lambda entry: entry.name)
        for entry in children:
            path = Path(entry.path)
            relative = f"{prefix}/{path.relative_to(root).as_posix()}"
            info = entry.stat(follow_symlinks=False)
            mode = stat.S_IMODE(info.st_mode)
            if stat.S_ISREG(info.st_mode):
                result[relative] = ("regular", mode, path.read_bytes())
            elif stat.S_ISLNK(info.st_mode):
                result[relative] = ("symlink", mode, os.readlink(path))
            elif stat.S_ISDIR(info.st_mode):
                pending.append(path)
            else:
                result[relative] = ("other", mode, None)
    return result


def _admit_committed_artifacts(corpus: Path, out: Path) -> str | None:
    try:
        for directory, kind in (
            (corpus / "decode_inputs", "real0.decode_inputs"),
            (corpus / "labels", "real0.labels"),
            (corpus / "linkage", "real0.linkage"),
            (out / "completions", "real0.completions"),
        ):
            load_artifact(directory, kind)
    except ArtifactRejection as exc:
        return str(exc)
    return None


def check(corpus: Path, out: Path) -> int:
    """Strictly admit evidence, then compare deterministic regeneration byte/type/mode."""

    rejection = _admit_committed_artifacts(corpus, out)
    if rejection is not None:
        print(f"real0-check artifact admission rejection: {rejection}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="proctor-real0-check-") as tmp:
        scratch = Path(tmp)
        scratch_corpus = scratch / "corpus"
        scratch_out = scratch / "run"
        build(scratch_corpus, scratch_out)

        expected = _tree_snapshot(corpus, "corpus") | _tree_snapshot(out, "run")
        actual = _tree_snapshot(scratch_corpus, "corpus") | _tree_snapshot(scratch_out, "run")
        if expected != actual:
            missing = sorted(set(expected) - set(actual))
            foreign = sorted(set(actual) - set(expected))
            changed = sorted(
                key for key in set(expected) & set(actual) if expected[key] != actual[key]
            )
            print(
                f"real0-check mismatch: missing={missing} foreign={foreign} changed={changed}",
                file=sys.stderr,
            )
            return 1
    print("real0-check: clean")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "check"):
        item = sub.add_parser(name)
        item.add_argument("--corpus", type=Path, default=Path("evidence/real0/corpus"))
        item.add_argument("--out", type=Path, default=Path("evidence/real0/run"))
    args = parser.parse_args(argv)
    if args.command == "build":
        if args.corpus.exists() or args.out.exists():
            print("real0 build refuses existing corpus or output paths", file=sys.stderr)
            return 1
        build(args.corpus, args.out)
        return 0
    return check(args.corpus, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
