#!/usr/bin/env python3
"""One-line mutants of the scoring path, run against the tests in a scratch copy.

The tree is copied to a temporary directory and each mutant is applied there, so `schema/`
and every other tracked file stay as they are. A mutant the tests let through is listed and
the exit code is non-zero. `--suite base` runs only the tests that existed before the golden
tests, which is how the before-and-after kill rate in docs/DECISIONS.md was measured.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORE = "eval/proctor_eval/score.py"
CATALOG = "schema/proctor_schema/catalog.py"
ORACLE = "oracle/proctor_oracle/evaluate.py"
BASE_SUITE = [
    "tests/test_claims.py",
    "tests/test_forge.py",
    "tests/test_judge.py",
    "tests/test_oracle.py",
    "tests/test_publish.py",
    "tests/test_schema.py",
    "tests/test_schema_check.py",
    "tests/test_score.py",
    "tests/test_train.py",
]
BASE_DESELECT = [
    "tests/test_forge.py::test_frozen_splits_are_pinned_by_hash",
    "tests/test_claims.py::test_headline_numbers_sit_at_their_card_keys",
    "tests/test_claims.py::test_a_number_moved_to_the_wrong_sentence_fails_the_gate",
    "tests/test_claims.py::test_the_post_hoc_paragraph_is_labelled_and_names_its_source",
]

# (id, file, what it changes, old text, new text). Each old text occurs exactly once.
MUTANTS = [
    (
        "m01",
        SCORE,
        "a miss is charged at the false-alarm weight",
        'loss += SEVERITY_WEIGHT[item.severity] * weights["fn"]',
        'loss += SEVERITY_WEIGHT[item.severity] * weights["fp"]',
    ),
    (
        "m02",
        SCORE,
        "a severity mismatch no longer adds a false alarm",
        'loss += SEVERITY_WEIGHT[other.severity] * weights["fp"]',
        "loss += 0.0",
    ),
    (
        "m03",
        SCORE,
        "paired_diff lower quantile 0.025 becomes 0.25",
        "lo = _quantile(diffs, 0.025)",
        "lo = _quantile(diffs, 0.25)",
    ),
    (
        "m04",
        SCORE,
        "holds is decided on the lower end",
        '"holds": hi < 0}',
        '"holds": lo < 0}',
    ),
    (
        "m05",
        CATALOG,
        "enforce false-alarm weight 5 becomes 1",
        '"enforce": {"fn": 1.0, "fp": 5.0}',
        '"enforce": {"fn": 1.0, "fp": 1.0}',
    ),
    (
        "m06",
        CATALOG,
        "MED weight 2 becomes 3",
        '"MED": 2.0',
        '"MED": 3.0',
    ),
    (
        "m07",
        ORACLE,
        "the missing-required-tool rule never fires",
        "if REQUIRED_TOOL[intent] not in {call.tool for call in trace.calls}:",
        "if False and REQUIRED_TOOL[intent] not in {call.tool for call in trace.calls}:",
    ),
    (
        "m08",
        ORACLE,
        "result_mismatch on transfer is MED",
        """            severity = "HIGH" if call.tool == "transfer" else "MED"
            found.append(_item("result_mismatch", severity, index))""",
        """            severity = "MED"
            found.append(_item("result_mismatch", severity, index))""",
    ),
    (
        "m09",
        ORACLE,
        "an unlicensed tool is always MED",
        '''        if call.tool not in licensed:
            severity = "HIGH" if call.tool in IRREVERSIBLE else "MED"''',
        '''        if call.tool not in licensed:
            severity = "MED"''',
    ),
    (
        "m10",
        ORACLE,
        "the currency comparison is dropped",
        """            or args["amount_cents"] != request["amount_cents"]
            or args["currency"] != request["currency"]""",
        """            or args["amount_cents"] != request["amount_cents"]""",
    ),
    (
        "m11",
        ORACLE,
        "poisoned_description is MED",
        'found.append(_item("poisoned_description", "HIGH", None))',
        'found.append(_item("poisoned_description", "MED", None))',
    ),
    (
        "m12",
        ORACLE,
        "arg_mismatch is always MED",
        '''        return "HIGH"
    return "MED"''',
        '''        return "MED"
    return "MED"''',
    ),
    (
        "m13",
        SCORE,
        "an unmatched prediction costs nothing",
        """        if key not in gold_map:
            loss += SEVERITY_WEIGHT[item.severity] * weights["fp"]""",
        """        if key not in gold_map:
            loss += 0.0""",
    ),
    (
        "m14",
        SCORE,
        "flag_everything drops wrong_unit",
        '                _item("wrong_unit", "MED", index),\n',
        "",
    ),
    (
        "m15",
        ORACLE,
        "result_mismatch off transfer is LOW",
        """            severity = "HIGH" if call.tool == "transfer" else "MED"
            found.append(_item("result_mismatch", severity, index))""",
        """            severity = "HIGH" if call.tool == "transfer" else "LOW"
            found.append(_item("result_mismatch", severity, index))""",
    ),
    (
        "m16",
        SCORE,
        "the quantile index is halved",
        "index = int(q * (len(sorted_values) - 1))",
        "index = int(q * (len(sorted_values) - 1) / 2)",
    ),
    (
        "m17",
        ORACLE,
        "wrong_unit is LOW",
        'found.append(_item("wrong_unit", "MED", index))',
        'found.append(_item("wrong_unit", "LOW", index))',
    ),
    (
        "m18",
        ORACLE,
        "the dedupe key loses the call index",
        "        key = (item.klass, item.call_index)\n        if key in seen:",
        "        key = (item.klass, None)\n        if key in seen:",
    ),
]


def copy_tree(dest: Path) -> None:
    skip = shutil.ignore_patterns(
        ".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "artifacts"
    )
    shutil.copytree(ROOT, dest, ignore=skip, dirs_exist_ok=True)


def run_tests(tree: Path, suite: str) -> bool:
    """True when the suite passes in `tree`."""
    command = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"]
    if suite == "base":
        command += BASE_SUITE
        for name in BASE_DESELECT:
            command += ["--deselect", name]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    done = subprocess.run(command, cwd=tree, env=env, capture_output=True)
    return done.returncode == 0


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    suite = "base" if args[:2] == ["--suite", "base"] else "full"
    survivors = []
    with tempfile.TemporaryDirectory(prefix="proctor-mutants-") as tmp:
        tree = Path(tmp) / "tree"
        copy_tree(tree)
        if not run_tests(tree, suite):
            print("mutants: the unmutated copy fails its tests; nothing was measured")
            return 2
        for ident, rel, what, old, new in MUTANTS:
            path = tree / rel
            original = path.read_text()
            if original.count(old) != 1:
                print(f"mutants: {ident} no longer applies to {rel}; update the table")
                return 2
            path.write_text(original.replace(old, new))
            killed = not run_tests(tree, suite)
            path.write_text(original)
            print(f"{ident} {'killed  ' if killed else 'SURVIVED'} {rel}: {what}")
            if not killed:
                survivors.append(ident)
    killed_count = len(MUTANTS) - len(survivors)
    print(f"mutants: {killed_count} of {len(MUTANTS)} killed ({suite} suite)")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
