"""Command line interface for the synthetic REAL-0 harness."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from proctor_eval.real0.canaries import generate_corpus
from proctor_eval.real0.harness import run_readiness


def build(corpus: Path, out: Path) -> None:
    generate_corpus(corpus)
    run_readiness(corpus, out)


def check(corpus: Path, out: Path) -> int:
    """Regenerate in scratch and fail unless every committed byte is identical."""

    with tempfile.TemporaryDirectory(prefix="proctor-real0-check-") as tmp:
        scratch = Path(tmp)
        scratch_corpus = scratch / "corpus"
        scratch_out = scratch / "run"
        build(scratch_corpus, scratch_out)

        def tree_bytes(root: Path, prefix: str) -> dict[str, bytes]:
            return {
                f"{prefix}/{path.relative_to(root).as_posix()}": path.read_bytes()
                for path in sorted(root.rglob("*"))
                if path.is_file()
            }

        expected = tree_bytes(corpus, "corpus") | tree_bytes(out, "run")
        actual = tree_bytes(scratch_corpus, "corpus") | tree_bytes(scratch_out, "run")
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
