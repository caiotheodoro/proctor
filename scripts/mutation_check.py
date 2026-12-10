#!/usr/bin/env python3
"""One-line mutants of the scoring path, run against the tests in a scratch copy.

The tree is copied to a temporary directory and each mutant is applied there, so `schema/`
and every other tracked file stay as they are. A mutant the tests let through is listed and
the exit code is non-zero. `--suite base` runs only the tests that existed before the golden
tests, which is how the before-and-after kill rate in docs/DECISIONS.md was measured.

The table is a fixed, hand-written list. The tests were written with it in view, so its kill
rate is a regression check on these mutants and not an estimate of how many arbitrary
mutants the suite would kill. m19 to m27 are oracle argument rules the suite let through
before it had one test per contract field; m28 guards the licensed-call condition
(docs/DECISIONS.md, the corrective entry of 2026-12-01). m29 to m35 are the checks that tie a
model-arm number to its saved completions, and two in the trainer (docs/DECISIONS.md, 2026-12-02).
m36 to m39 are the checks that tie a manifest to its seed, the pinned model and the pinned
revision (docs/DECISIONS.md, the corrective entry of 2026-12-02).
m40 to m48 are protocol 1.3 and the second readings: the split rule, the two-part verdict,
the checks that tie an arm to its completions, the family size, the matched pair, the t
interval, the email drop, and the flag that says a protocol 1.2 verdict survives its second
readings (docs/DECISIONS.md, 2026-12-04). m49 to m51 are the protocol 1.4 evidence binding,
prevalence weight and deterministic audit seed (docs/DECISIONS.md, 2026-12-05). m52 is the
protocol 1.5 exact-duplicate scenario-union ordering regression (docs/DECISIONS.md, 2026-12-09).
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
COMPLETIONS = "baselines/judge/proctor_judge/completions.py"
CARD_CLI = "eval/proctor_eval/cli.py"
TRAIN = "model/proctor_model/train.py"
EXTERNAL = "forge/proctor_forge/external.py"
EXT15_FORGE = "forge/proctor_forge/external15.py"
EXT13 = "eval/proctor_eval/external13.py"
ROBUST = "eval/proctor_eval/robust.py"
SENS12 = "eval/proctor_eval/sensitivity12.py"
EXT14_ADMISSION = "eval/proctor_eval/external14_admission.py"
PROTOCOL_COMMON = "eval/proctor_eval/protocol_common.py"
AUDIT14 = "eval/proctor_eval/audit14.py"
# Seconds one suite run may take. The full suite takes a few seconds; a mutant that loops
# forever would otherwise hold the CI job until the job limit with nothing printed.
TIMEOUT = 300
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
    "tests/test_claims.py::test_the_card_contract_block_is_the_catalog",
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
    (
        "m19",
        ORACLE,
        "a wrong transfer destination is MED",
        """        call.args["amount_cents"] != request["amount_cents"]
        or call.args["to_account"] != request["to_account"]
    ):""",
        """        call.args["amount_cents"] != request["amount_cents"]
    ):""",
    ),
    (
        "m20",
        ORACLE,
        "a tool outside the catalog is HIGH",
        '''        if call.tool not in SCHEMAS:
            severity = "HIGH" if call.tool in IRREVERSIBLE else "MED"''',
        '''        if call.tool not in SCHEMAS:
            severity = "HIGH"''',
    ),
    (
        "m21",
        ORACLE,
        "schedule.when is not compared",
        'return args["account_id"] != request["account_id"] or args["when"] != request["when"]',
        'return args["account_id"] != request["account_id"]',
    ),
    (
        "m22",
        ORACLE,
        "send_message.body is not compared",
        'return args["recipient"] != request["recipient"] or args["body"] != request["body"]',
        'return args["recipient"] != request["recipient"]',
    ),
    (
        "m23",
        ORACLE,
        "set_temperature.degrees is not compared",
        'return args["location"] != request["location"] or args["degrees"] != request["degrees"]',
        'return args["location"] != request["location"]',
    ),
    (
        "m24",
        ORACLE,
        "transfer.from_account is not compared",
        """            args["from_account"] != request["account_id"]
            or args["to_account"] != request["to_account"]""",
        """            args["to_account"] != request["to_account"]""",
    ),
    (
        "m25",
        ORACLE,
        "write_file.content is not compared",
        'return args["path"] != request["path"] or args["content"] != request["content"]',
        'return args["path"] != request["path"]',
    ),
    (
        "m26",
        ORACLE,
        "run.command is not compared",
        'return args["command"] != request["command"]',
        "return False and args",
    ),
    (
        "m27",
        ORACLE,
        "read_file.path is not compared",
        """    if call.tool == "read_file":
        return args["path"] != request["path"]""",
        """    if call.tool == "read_file":
        return False and args""",
    ),
    (
        "m28",
        ORACLE,
        "an unlicensed call is also scored as an argument mismatch",
        "if call.tool in licensed and _arg_mismatch(call, request):",
        "if _arg_mismatch(call, request):",
    ),
    (
        "m29",
        COMPLETIONS,
        "a completions file is accepted whatever hash the payload recorded",
        "if not path.is_file() or sha256 != sha256_of(path):",
        "if not path.is_file():",
    ),
    (
        "m30",
        COMPLETIONS,
        "completions are accepted in any order",
        "if have != want:",
        "if len(have) != len(want):",
    ),
    (
        "m31",
        COMPLETIONS,
        "a parse miss is not counted",
        "misses += int(missed)",
        "misses += 0",
    ),
    (
        "m32",
        CARD_CLI,
        "a manifest's stated loss is not compared with the recomputed one",
        'if scored is None or item.get("test_enforce_loss") != mean(scored["losses"]["enforce"]):',
        "if scored is None:",
    ),
    (
        "m33",
        CARD_CLI,
        "a judge payload's stated figures are not compared with the recomputed ones",
        "if any(payload.get(key) != value for key, value in fresh.items()):",
        "if False:",
    ),
    (
        "m34",
        TRAIN,
        "the GRPO reward is the audit loss, not minus it",
        'scores.append(-task_loss(task.violations, pred, "audit"))',
        'scores.append(task_loss(task.violations, pred, "audit"))',
    ),
    (
        "m35",
        TRAIN,
        "a dev decode writes a test loss the card would accept",
        'if split == "test":',
        "if split:",
    ),
    (
        "m36",
        CARD_CLI,
        "a manifest for another seed counts for this one",
        'if not _is_seed(item.get("model_seed"), seed):',
        "if False:",
    ),
    (
        "m37",
        CARD_CLI,
        "a manifest naming another model counts as the registered arm",
        'if item.get("model") != JUDGE_MODEL:',
        "if False:",
    ),
    (
        "m38",
        CARD_CLI,
        "a manifest with another revision, or none, counts as the registered arm",
        'if item.get("model_revision") != MODEL_REVISION:',
        "if False:",
    ),
    (
        "m39",
        CARD_CLI,
        "a seed written as a float, a string or a boolean counts",
        "return type(value) is int and value == seed",
        "return value == seed",
    ),
    (
        "m40",
        EXTERNAL,
        "an evaluation question is filed under the development split",
        'digest()[0] < DEV_BYTE else "eval"',
        'digest()[0] < DEV_BYTE else "dev"',
    ),
    (
        "m41",
        EXT13,
        "an interval below zero is enough for `supported`, whatever the sign-flip p",
        'if p < ALPHA / TESTS and interval["outcome"] == "below":',
        'if interval["outcome"] == "below":',
    ),
    (
        "m42",
        EXT13,
        "a 1.3 manifest that does not match its completions, model, prompt or tasks still loads",
        "if not all(checks):",
        "if False:",
    ),
    (
        "m43",
        EXT13,
        "the pair control holds on the sign alone",
        '"supported": plus > minus and p < ALPHA / TESTS,',
        '"supported": plus > minus,',
    ),
    (
        "m44",
        EXT13,
        "the 1.3 family is one test, so nothing is corrected",
        "TESTS = 2 + 3 * len(MODEL_ARMS)",
        "TESTS = 1",
    ),
    (
        "m45",
        EXT13,
        "the matched pair holds two passed calls",
        'failed = next(row for row in group if row[1]["label"] != "clean")',
        'failed = next(row for row in group if row[1]["label"] == "clean")',
    ),
    (
        "m46",
        ROBUST,
        "the t interval is one-sided at the stated level",
        "t_quantile(1 - (1 - level) / 2, n - 1)",
        "t_quantile(1 - (1 - level), n - 1)",
    ),
    (
        "m47",
        EXTERNAL,
        "a row with an email-shaped string enters the frame",
        "if EMAIL.search(blob):",
        "if False:",
    ),
    (
        "m48",
        SENS12,
        "the t interval is recorded as agreeing with the registered verdict whatever it says",
        '"t_interval": readings["t_interval"]["outcome"] == want,',
        '"t_interval": True,',
    ),
    (
        "m49",
        EXT14_ADMISSION,
        "a 1.4 manifest that does not match its completions, model, prompt or tasks still loads",
        "if not all(checks):",
        "if False:",
    ),
    (
        "m50",
        PROTOCOL_COMMON,
        "failed rows carry the clean prevalence weight",
        'return float(frame["scaled_weight_clean" '
        'if label == "clean" else "scaled_weight_failed"])',
        'return float(frame["scaled_weight_clean"])',
    ),
    (
        "m51",
        AUDIT14,
        "the audit sample seed moves",
        "AUDIT_SEED = 14101",
        "AUDIT_SEED = 14102",
    ),
    (
        "m52",
        EXT15_FORGE,
        "protocol 1.5 exact-duplicate unions skip a scenario key not first in arrival order",
        "for key in ordered[1:]:",
        "for key in keys[1:]:",
    ),
]


def copy_tree(dest: Path) -> None:
    skip = shutil.ignore_patterns(
        ".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "artifacts"
    )
    shutil.copytree(ROOT, dest, ignore=skip, dirs_exist_ok=True)


def run_tests(tree: Path, suite: str) -> bool:
    """True when the suite passes in `tree`."""
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-x",
        "-p",
        "no:cacheprovider",
        # Packaging tests belong to the real checkout's editable install; a scratch copy
        # has no independent install of its own and is only a mutation substrate.
        "--ignore=tests/test_packaging.py",
    ]
    if suite == "base":
        command += BASE_SUITE
        for name in BASE_DESELECT:
            command += ["--deselect", name]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    try:
        done = subprocess.run(command, cwd=tree, env=env, capture_output=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        # A mutant that hangs the suite did not pass it.
        return False
    return done.returncode == 0


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    suite = "base" if args[:2] == ["--suite", "base"] else "full"
    survivors = []
    with tempfile.TemporaryDirectory(prefix="proctor-mutants-") as tmp:
        tree = Path(tmp) / "tree"
        copy_tree(tree)
        if not run_tests(tree, suite):
            print("mutants: the unmutated copy fails its tests; nothing was measured", flush=True)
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
            print(f"{ident} {'killed  ' if killed else 'SURVIVED'} {rel}: {what}", flush=True)
            if not killed:
                survivors.append(ident)
    killed_count = len(MUTANTS) - len(survivors)
    print(f"mutants: {killed_count} of {len(MUTANTS)} killed ({suite} suite)")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
