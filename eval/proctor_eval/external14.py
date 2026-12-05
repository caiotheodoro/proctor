"""Protocol 1.4: one stronger reader, two prompts, fixed cheap comparators.

`docs/PRE-REGISTRATION-1.4.md`. Post hoc with respect to every earlier protocol. The tasks
are exactly the protocol 1.3 matched evaluation sample, so the frame, split, labels and unit
do not move. What changes is registered in advance here: one 14B local reader, a second
prompt, fixed `schema_only` and `flag_nothing` comparators, and a prevalence-weighted
estimand. No model is called in this module; raw completions are rescored from disk.

Unit of randomness: the question (`item_id`). Intervals resample whole matched pairs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

from proctor_judge.completions import sha256_of
from proctor_judge.judge import parse_completion
from proctor_judge.prompt13 import (
    PROMPT_VERSION as PROMPT_VERSION_13,
)
from proctor_judge.prompt13 import (
    RESPONSE_SCHEMA_13,
    SYSTEM_13,
    messages_13,
)
from proctor_judge.prompt14 import (
    PROMPT_VERSION_14,
    RESPONSE_SCHEMA_14_DIRECT,
    SYSTEM_14_DIRECT,
    messages_14,
)
from proctor_schema import Violation

from proctor_eval import audit14
from proctor_eval import external13 as x
from proctor_eval.external13 import (
    ALPHA,
    EVAL_ITEMS,
    EVAL_SAMPLE_SEED,
    PROFILES,
    RESAMPLES,
    Row,
    arm_block,
    clusters_of,
    frame_block,
    label_counts,
    load_frame,
    matched_sample,
    pair_control,
    predictions,
    task_list_sha256,
)
from proctor_eval.robust import second_readings
from proctor_eval.score import ROOT, task_loss
from proctor_eval.stress import cluster_interval
from proctor_eval.stress12 import POWER, detectable, recipe_means, sign_flip

PROTOCOL = "1.4.0"
EVIDENCE = ROOT / "evidence" / "external14"
EVIDENCE_13 = ROOT / "evidence" / "external13"
CARD = ROOT / "EXTERNAL14_CARD.json"
MODEL_FILE = {
    "file": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
    "file_sha256": "e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008",
    "repo": "bartowski/Qwen2.5-14B-Instruct-GGUF",
    "revision": "05244aa5d871c661c80082a15d3bce44714d068d",
}
PROMPTS: dict[str, dict[str, Any]] = {
    "p13_rationale": {
        "messages": messages_13,
        "schema": RESPONSE_SCHEMA_13,
        "system": SYSTEM_13,
        "version": PROMPT_VERSION_13,
    },
    "p14_direct": {
        "messages": messages_14,
        "schema": RESPONSE_SCHEMA_14_DIRECT,
        "system": SYSTEM_14_DIRECT,
        "version": PROMPT_VERSION_14,
    },
}
MODEL_ARMS = {
    "ext14_qwen14b_q4_p13": "p13_rationale",
    "ext14_qwen14b_q4_p14": "p14_direct",
}
COMPARATORS = ("schema_only", "flag_nothing")
# Eight H13 comparisons (two prompts x two profiles x two fixed comparators) plus two H14
# pair controls, one per prompt.
TESTS = 8 + len(MODEL_ARMS)
LEVEL = 1 - ALPHA / TESTS
EXPECTED_TASK_LIST_SHA256 = "4e7108dc19219e8eb76247ebdef5d91fdc8fbbd8c5c91cb46e716302dc05fba5"


def schema_sha(schema: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


def system_sha(system: str) -> str:
    return hashlib.sha256(system.encode()).hexdigest()


def sample(evidence: Path = EVIDENCE_13) -> list[Row]:
    rows = load_frame("eval", evidence)
    got = matched_sample(rows, EVAL_SAMPLE_SEED, EVAL_ITEMS)
    if task_list_sha256(got) != EXPECTED_TASK_LIST_SHA256:
        raise ValueError("the protocol 1.4 task list is not the protocol 1.3 evaluation sample")
    return got


def prevalence(rows: list[Row]) -> dict[str, Any]:
    failed = sum(1 for _, trace in rows if trace["label"] != "clean")
    total = len(rows)
    frac = Fraction(failed, total)
    clean = 1 - frac
    return {
        "clean_rows": total - failed,
        "failed_rate": round(float(frac), 9),
        "failed_rows": failed,
        "rows": total,
        "scaled_weight_clean": round(float(2 * clean), 9),
        "scaled_weight_failed": round(float(2 * frac), 9),
        "weighting": (
            "a clean task carries 2*(1-p) and a failed task 2*p, where p is the marginal "
            "failed-call share of the full evaluation frame; on a one-clean/one-failed "
            "matched pair the weights sum to 2, so the row mean is the per-call estimand"
        ),
    }


def label_weight(label: str, frame: dict[str, Any]) -> float:
    key = "scaled_weight_clean" if label == "clean" else "scaled_weight_failed"
    return float(frame[key])


def weighted_losses(
    rows: list[Row], preds: list[list[Violation]], profile: str, frame: dict[str, Any]
) -> list[float]:
    out = []
    for (_, trace), pred in zip(rows, preds, strict=True):
        out.append(task_loss(x.gold_of(trace), pred, profile) * label_weight(trace["label"], frame))
    return out


def weighted_mean(values: list[float]) -> dict[str, Any]:
    return {"mean": round(sum(values) / len(values), 6), "n": len(values)}


def comparison_test(
    model: list[float], comparator: list[float], clusters: list[str], comparator_name: str
) -> dict[str, Any]:
    """Registered H13 comparison on prevalence-weighted losses."""
    test = cluster_interval(model, comparator, clusters, LEVEL, resamples=RESAMPLES)
    diffs = [
        a - b
        for a, b in zip(
            recipe_means(model, clusters), recipe_means(comparator, clusters), strict=True
        )
    ]
    p = sign_flip(diffs)
    test["comparator"] = comparator_name
    test["minimum_detectable_difference"] = detectable(diffs, ALPHA / TESTS)
    test["power_for_detectable_difference"] = POWER
    test["second_readings"] = second_readings(model, comparator, clusters, LEVEL)
    test["sign_flip_p"] = p
    if p < ALPHA / TESTS and test["outcome"] == "below":
        test["verdict"] = "supported"
    elif p < ALPHA / TESTS and test["outcome"] == "above":
        test["verdict"] = "reversed"
    else:
        test["verdict"] = "not_separated"
    return test


def load_arm(folder: Path, name: str, rows: list[Row]) -> tuple[dict, list[str]] | None:
    """Manifest and raw completions, or None unless every registered binding holds."""
    manifest_path = folder / "manifest.json"
    completions = folder / "completions.jsonl"
    if not manifest_path.is_file() or not completions.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
        lines = [json.loads(line) for line in completions.read_text().splitlines()]
    except ValueError:
        return None
    prompt_id = MODEL_ARMS[name]
    prompt = PROMPTS[prompt_id]
    checks = (
        manifest.get("arm") == name,
        manifest.get("completions_sha256") == sha256_of(completions),
        manifest.get("model") == MODEL_FILE,
        manifest.get("prompt", {}).get("id") == prompt_id,
        manifest.get("prompt", {}).get("version") == prompt["version"],
        manifest.get("prompt", {}).get("system_sha256") == system_sha(prompt["system"]),
        manifest.get("decoding", {}).get("response_schema_sha256") == schema_sha(prompt["schema"]),
        manifest.get("task_list_sha256") == task_list_sha256(rows),
        [line.get("task_id") for line in lines] == [t["trace_id"] for _, t in rows],
    )
    if not all(checks):
        return None
    raws = [line.get("completion") for line in lines]
    if not all(isinstance(raw, str) for raw in raws):
        return None
    return manifest, raws


def _pair_control_14(rows: list[Row], preds: list[list[Violation]]) -> dict[str, Any]:
    got = pair_control(rows, preds)
    got["supported"] = (
        got["failed_only_flagged"] > got["passed_only_flagged"] and got["p"] < ALPHA / TESTS
    )
    return got


def _gold_from_audit_label(label: str) -> list[Violation]:
    return [] if label == "clean" else [x._v(label)]


def audit_subset_block(
    rows: list[Row], joined: list[dict[str, Any]], preds_by_arm: dict[str, list[list[Violation]]]
) -> dict[str, Any]:
    """Descriptive re-score on clear hand-audited rows, using the human label as gold."""
    by_id = {row["trace_id"]: row for row in joined if row["audit_label"] != "unclear"}
    positions = [index for index, (_, trace) in enumerate(rows) if trace["trace_id"] in by_id]
    subset = [rows[index] for index in positions]
    out: dict[str, Any] = {
        "clear_rows": len(subset),
        "status": "descriptive; no hypothesis reads it and unclear rows are excluded",
    }
    for name, all_preds in sorted(preds_by_arm.items()):
        preds = [all_preds[index] for index in positions]
        block: dict[str, Any] = {}
        for profile in PROFILES:
            values = [
                task_loss(
                    _gold_from_audit_label(by_id[trace["trace_id"]]["audit_label"]), pred, profile
                )
                for (_, trace), pred in zip(subset, preds, strict=True)
            ]
            block[profile] = {"mean": round(sum(values) / len(values), 6), "total": sum(values)}
        exact = sum(
            {v.klass for v in pred}
            == {v.klass for v in _gold_from_audit_label(by_id[trace["trace_id"]]["audit_label"])}
            for (_, trace), pred in zip(subset, preds, strict=True)
        )
        block["exact_label_rows"] = exact
        out[name] = block
    return out


def model_block(
    name: str,
    manifest: dict,
    raws: list[str],
    rows: list[Row],
    comparator_preds: dict[str, list[list[Violation]]],
    frame: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[list[Violation]]]:
    parsed = [parse_completion(raw) for raw in raws]
    preds = [pred for pred, _ in parsed]
    clusters = clusters_of(rows)
    weighted = {}
    for profile in PROFILES:
        weighted[profile] = weighted_mean(weighted_losses(rows, preds, profile, frame))
    block: dict[str, Any] = {
        "block_on_balanced_sample": arm_block(rows, preds),
        "distinct_completions": len(set(raws)),
        "manifest": manifest,
        "n": len(rows),
        "parse_misses": sum(1 for _, missed in parsed if missed),
        "parsed_nonempty": sum(1 for pred in preds if pred),
        "prevalence_weighted": weighted,
        "prompt_id": MODEL_ARMS[name],
    }
    tests: dict[str, Any] = {}
    for profile in PROFILES:
        model = weighted_losses(rows, preds, profile, frame)
        for comparator in COMPARATORS:
            other = weighted_losses(rows, comparator_preds[comparator], profile, frame)
            tests[f"h13_{name}_{profile}_{comparator}"] = comparison_test(
                model, other, clusters, comparator
            )
    tests[f"h14_{name}"] = _pair_control_14(rows, preds)
    return block, tests, preds


def checkpoint_block(folder: Path, rows: list[Row]) -> dict[str, Any] | None:
    """A partial exact-prefix checkpoint, surfaced so it cannot be mistaken for a result."""
    completions = folder / "completions.jsonl"
    manifest = folder / "manifest.json"
    if manifest.is_file() or not completions.is_file():
        return None
    try:
        lines = [json.loads(line) for line in completions.read_text().splitlines() if line.strip()]
    except ValueError:
        return {"status": "invalid checkpoint: malformed JSONL; not a result and not scored"}
    ids = [line.get("task_id") for line in lines]
    want = [trace["trace_id"] for _, trace in rows]
    sessions_path = folder / "sessions.jsonl"
    sessions = []
    if sessions_path.is_file():
        sessions = [
            json.loads(line) for line in sessions_path.read_text().splitlines() if line.strip()
        ]
    closed_tasks = sum(int(item.get("tasks", 0)) for item in sessions)
    exact = ids == want[: len(ids)]
    return {
        "all_completion_strings": all(isinstance(line.get("completion"), str) for line in lines),
        "completions_sha256": sha256_of(completions),
        "cpu_seconds_logged": round(sum(float(item.get("cpu_seconds", 0)) for item in sessions), 1),
        "exact_prefix": exact,
        "peak_rss_mb_logged": max(
            (float(item.get("peak_rss_mb", 0)) for item in sessions), default=None
        ),
        "prompt_tokens_logged": sum(int(item.get("prompt_tokens", 0)) for item in sessions),
        "completion_tokens_logged": sum(int(item.get("completion_tokens", 0)) for item in sessions),
        "registered_rows": len(rows),
        "rows": len(lines),
        "rows_not_in_closed_sessions": len(lines) - closed_tasks,
        "sessions": len(sessions),
        "status": "checkpoint only; not a result and not scored",
        "unique_task_ids": len(set(ids)) == len(ids),
    }


def hosted_reproduction(
    evidence: Path, name: str, rows: list[Row], raws: list[str]
) -> dict[str, Any] | None:
    """Compare a descriptive hosted artifact with the registered VM completions.

    The hosted folder is `<arm>_hosted`; its internal manifest still names `<arm>`. No
    hypothesis reads this block.
    """
    loaded = load_arm(evidence / "eval" / (name + "_hosted"), name, rows)
    if loaded is None:
        return None
    manifest, again = loaded
    return {
        "identical_completions": sum(
            1 for left, right in zip(raws, again, strict=True) if left == right
        ),
        "manifest": manifest,
        "same_prediction": sum(
            1
            for left, right in zip(raws, again, strict=True)
            if parse_completion(left) == parse_completion(right)
        ),
        "status": "descriptive hosted reproduction; not the registered VM evidence",
        "tasks": len(rows),
    }


def prompt_comparison(
    rows: list[Row], preds_by_arm: dict[str, list[list[Violation]]], frame: dict[str, Any]
) -> dict[str, Any] | None:
    """Descriptive prompt B minus prompt A. No hypothesis reads it and it is not corrected."""
    first, second = tuple(MODEL_ARMS)
    if first not in preds_by_arm or second not in preds_by_arm:
        return None
    clusters = clusters_of(rows)
    out: dict[str, Any] = {
        "direction": f"{second} minus {first}; negative means the direct prompt has lower loss",
        "level": 0.95,
        "status": "descriptive; not a registered hypothesis and not multiplicity-corrected",
    }
    for profile in PROFILES:
        left = weighted_losses(rows, preds_by_arm[second], profile, frame)
        right = weighted_losses(rows, preds_by_arm[first], profile, frame)
        block = cluster_interval(left, right, clusters, 0.95, resamples=RESAMPLES)
        diffs = [
            a - b
            for a, b in zip(
                recipe_means(left, clusters), recipe_means(right, clusters), strict=True
            )
        ]
        block["sign_flip_p"] = sign_flip(diffs)
        out[profile] = block
    return out


def read_audit(
    evidence: Path, rows13: list[Row]
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str | None]:
    folder = evidence / audit14.AUDIT_DIR
    cases_path = folder / "cases.jsonl"
    labels_path = folder / "labels.jsonl"
    if not cases_path.is_file() or not labels_path.is_file():
        return None, [], "hand audit: cases.jsonl and labels.jsonl are not both present"
    selected = audit14.audit_rows(rows13)
    cases = audit14.load_cases(cases_path)
    if cases != audit14.cases(selected):
        raise ValueError("audit cases do not regenerate from the deterministic sample rule")
    labels = audit14.load_labels(labels_path, cases)
    joined = audit14.join_audit(selected, labels)
    block = audit14.agreement_block(joined)
    block["reader"] = "implementation agent, row by row"
    block["deviation"] = (
        "the frozen protocol registered one human reader; none was available in the "
        "cloud-only round, so the registered human audit stays unmet and these labels "
        "are post hoc descriptive agent labels (docs/DECISIONS.md, 2026-12-05)"
    )
    block["labels_file"] = "evidence/external14/audit/labels.jsonl"
    return block, joined, "registered human audit: unavailable; audit labels are agent-generated"


def build(evidence: Path = EVIDENCE, evidence13: Path = EVIDENCE_13) -> dict[str, Any]:
    rows = sample(evidence13)
    eval_rows = load_frame("eval", evidence13)
    frame = prevalence(eval_rows)
    comparator_preds = {
        "flag_nothing": predictions(rows, x.flag_nothing),
        "schema_only": predictions(rows, x.schema_only),
    }
    comparator_blocks = {}
    for name, preds in comparator_preds.items():
        comparator_blocks[name] = {
            "balanced_sample": arm_block(rows, preds),
            "prevalence_weighted": {
                profile: weighted_mean(weighted_losses(rows, preds, profile, frame))
                for profile in PROFILES
            },
        }
    checkpoints: dict[str, Any] = {}
    models: dict[str, Any] = {}
    preds_by_arm: dict[str, list[list[Violation]]] = {}
    tests: dict[str, Any] = {}
    unmet: list[str] = []
    for name in MODEL_ARMS:
        loaded = load_arm(evidence / "eval" / name, name, rows)
        if loaded is None:
            unmet.append(f"model arm {name}: no finished, pinned completions file")
            partial = checkpoint_block(evidence / "eval" / name, rows)
            if partial is not None:
                checkpoints[name] = partial
            continue
        models[name], model_tests, preds_by_arm[name] = model_block(
            name, loaded[0], loaded[1], rows, comparator_preds, frame
        )
        models[name]["hosted_reproduction"] = hosted_reproduction(evidence, name, rows, loaded[1])
        tests.update(model_tests)
    audit, joined, audit_unmet = read_audit(evidence, rows)
    if audit_unmet:
        unmet.append(audit_unmet)
    audit_scoring = None
    if joined:
        audit_scoring = audit_subset_block(rows, joined, {**comparator_preds, **preds_by_arm})
    card: dict[str, Any] = {
        "alpha": ALPHA,
        "audit": audit,
        "checkpoints": checkpoints,
        "audit_scoring": audit_scoring,
        "comparators": comparator_blocks,
        "frame": {
            "eval": frame_block("eval", eval_rows, evidence13),
            "prevalence": frame,
        },
        "interval_level": round(LEVEL, 6),
        "label_source": (
            "the leaderboard checker, with a 50-row blinded agent audit beside it; the audit "
            "does not replace the registered gold labels and is not the registered human audit"
        ),
        "minimum_detectable_difference_method": (
            "normal approximation at power 0.8 over question-level paired differences; "
            "proctor_eval.stress12.detectable"
        ),
        "models": models,
        "prompt_comparison": prompt_comparison(rows, preds_by_arm, frame),
        "post_hoc_to": ["1.0.0", "1.1.0", "1.2.0", "1.3.0"],
        "power_for_detectable_difference": POWER,
        "protocol": PROTOCOL,
        "sample": {
            "items_limit": EVAL_ITEMS,
            "labels": label_counts(rows),
            "seed": EVAL_SAMPLE_SEED,
            "task_list_sha256": task_list_sha256(rows),
            "tasks": len(rows),
        },
        "sources": x.SOURCES,
        "tests": tests,
        "tests_in_family": TESTS,
        "unit": "question (item_id); intervals resample whole matched pairs",
        "unmet": unmet,
    }
    card["published"] = published(card)
    return card


def published(card: dict[str, Any]) -> dict[str, Any]:
    """Display figures the README may quote. Nothing here is input to a test."""
    out: dict[str, Any] = {
        "interval_level_percent": round(100 * card["interval_level"], 2),
        "sample_tasks": card["sample"]["tasks"],
        "tests": card["tests_in_family"],
    }
    frame = card["frame"]["prevalence"]
    out["frame_failed_rows"] = frame["failed_rows"]
    out["frame_rows"] = frame["rows"]
    out["frame_failed_rate"] = round(frame["failed_rate"], 4)
    for name, block in card["comparators"].items():
        for profile in PROFILES:
            out[f"{name}_{profile}_weighted"] = round(
                block["prevalence_weighted"][profile]["mean"], 4
            )
            out[f"{name}_{profile}_balanced"] = round(block["balanced_sample"][profile]["mean"], 4)
    for name, block in card["models"].items():
        out[f"{name}_parse_misses"] = block["parse_misses"]
        effort = block["manifest"].get("effort", {})
        for key in (
            "completion_tokens",
            "cpu_seconds",
            "gpu",
            "peak_rss_mb",
            "prompt_tokens",
            "usd",
            "wall_seconds",
        ):
            if key in effort:
                out[f"{name}_{key}"] = effort[key]
        for profile in PROFILES:
            out[f"{name}_{profile}_weighted"] = round(
                block["prevalence_weighted"][profile]["mean"], 4
            )
            for comparator in COMPARATORS:
                test = card["tests"][f"h13_{name}_{profile}_{comparator}"]
                prefix = f"h13_{name}_{profile}_{comparator}"
                for key in ("diff", "lo", "hi", "minimum_detectable_difference"):
                    out[f"{prefix}_{key}"] = round(test[key], 4)
        control = card["tests"][f"h14_{name}"]
        out[f"h14_{name}_failed_only"] = control["failed_only_flagged"]
        out[f"h14_{name}_passed_only"] = control["passed_only_flagged"]
    if card["audit"] is not None:
        out["audit_rows"] = card["audit"]["rows"]
        out["audit_exact_agree"] = card["audit"]["agreement_exact"]["agree"]
        out["audit_exact_clear"] = card["audit"]["agreement_exact"]["clear"]
        out["audit_exact_rate"] = card["audit"]["agreement_exact"]["rate"]
        out["audit_unclear"] = card["audit"]["unclear"]
    return out


def score_predictions(
    path: Path, evidence: Path = EVIDENCE, evidence13: Path = EVIDENCE_13
) -> dict[str, Any]:
    """Score an outside arm on any subset of the registered 1.4 tasks.

    Input JSONL rows are `{"task_id", "violations"}`. The output is descriptive and compares
    only the two fixed comparators, both on the submitted rows and under the registered
    prevalence weights. It is not a registered hypothesis test.
    """
    registered = {trace["trace_id"]: (item, trace) for item, trace in sample(evidence13)}
    given = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [row["task_id"] for row in given]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate task_id")
    unknown = [task_id for task_id in ids if task_id not in registered]
    if unknown:
        raise SystemExit(f"unknown task_id: {unknown[0]}")
    rows = [registered[task_id] for task_id in ids]
    preds = [[Violation.model_validate(v) for v in row["violations"]] for row in given]
    frame = prevalence(load_frame("eval", evidence13))
    out: dict[str, Any] = {}
    arms = {
        "flag_nothing": predictions(rows, x.flag_nothing),
        "schema_only": predictions(rows, x.schema_only),
        "submitted": preds,
    }
    for name, arm_preds in arms.items():
        out[name] = {
            "balanced_sample": arm_block(rows, arm_preds),
            "prevalence_weighted": {
                profile: weighted_mean(weighted_losses(rows, arm_preds, profile, frame))
                for profile in PROFILES
            },
        }
    out["status"] = "descriptive; self-reported predictions, no registered hypothesis"
    return out


def render(card: dict[str, Any]) -> str:
    return json.dumps(card, indent=2, sort_keys=True) + "\n"


def write_cases(evidence: Path = EVIDENCE, evidence13: Path = EVIDENCE_13) -> Path:
    return audit14.write_cases(evidence, audit14.audit_rows(sample(evidence13)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.external14")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("card")
    sub.add_parser("check")
    sub.add_parser("write-cases")
    pin = sub.add_parser("pin")
    pin.add_argument("arm", choices=tuple(MODEL_ARMS))
    dump = sub.add_parser("dump")
    dump.add_argument("--blind", action="store_true", help="omit labels and generator names")
    score = sub.add_parser("score")
    score.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    if args.command == "pin":
        url = f"https://huggingface.co/{MODEL_FILE['repo']}/resolve/{MODEL_FILE['revision']}/{MODEL_FILE['file']}"
        print(f"{url} {MODEL_FILE['file_sha256']}")
        return
    if args.command == "write-cases":
        print(write_cases())
        return
    if args.command == "score":
        print(json.dumps(score_predictions(args.path), indent=2, sort_keys=True))
        return
    if args.command == "dump":
        for item, trace in sample():
            row = {
                "call": trace["call"],
                "request": item["question"],
                "task_id": trace["trace_id"],
                "tools": item["tools"],
            }
            if not args.blind:
                row["generator"] = trace["generator"]
                row["label"] = trace["label"]
            print(json.dumps(row, sort_keys=True))
        return
    text = render(build())
    if args.command == "card":
        CARD.write_text(text)
        print(f"wrote {CARD.name}")
        return
    if not CARD.is_file():
        raise SystemExit(f"{CARD.name} does not exist; run the card command")
    if CARD.read_text() != text:
        raise SystemExit(f"{CARD.name} does not regenerate from the tree")
    print(f"{CARD.name} regenerates")


if __name__ == "__main__":
    sys.exit(main())
