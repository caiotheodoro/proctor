"""Protocol 1.1: the stress population, its cheap arms, and a recipe-clustered analysis.

Everything here is outside the frozen 1.0 protocol and post hoc with respect to it. The 1.1
protocol is `docs/PRE-REGISTRATION-1.1.md`; the card is `STRESS_CARD.json`, which this module
writes and `tests/test_stress.py` regenerates. No model is called: a model arm is read from a
saved completions file whose SHA-256 its manifest names, and rescored here.

Unit of randomness: the recipe. A task inside a recipe differs from its neighbours only in
drawn values, so tasks are not independent draws of the thing a reader wants to generalise
over. Intervals resample recipes with replacement and carry every task of a drawn recipe.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from proctor_forge import generate
from proctor_forge.stress import (
    RECIPES,
    STRESS_EVAL_SEED,
    STRESS_PER_RECIPE,
    family_of,
    generate_stress,
    recipe_of,
)
from proctor_judge.completions import read_completions, sha256_of
from proctor_judge.judge import parse_completion
from proctor_schema import BOOTSTRAP_SEED, Task, Trace, Violation
from proctor_schema_check import schema_only

from proctor_eval.evidence import (
    EvidenceShapeError,
    strict_json_file,
    verify_frozen_bytes,
)
from proctor_eval.evidence_manifests import (
    PROTOCOL11_MANIFEST_SCHEMA,
    exact_schema_errors,
)
from proctor_eval.posthoc import (
    fit_train_lookup,
    flag_nothing,
    oracle_ceiling,
    skeleton,
    train_lookup_arm,
)
from proctor_eval.score import ROOT, _legacy_task_loss, flag_everything, task_loss
from proctor_eval.strict_json import StrictJSONError, strict_json_int_equal

PROFILES = ("audit", "enforce")
CLASSES = (
    "wrong_tool",
    "wrong_unit",
    "schema_break",
    "arg_mismatch",
    "result_mismatch",
    "poisoned_description",
)
RESAMPLES = 5000
TESTS = 6
ALPHA = 0.05
MODEL_ARM = "judge_q4_json"
SECONDARY_ARM = "judge_q4_json_05b"
# The model file each arm must name. A manifest that names another file is another arm.
MODEL_PINS = {
    MODEL_ARM: {
        "file": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "file_sha256": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "revision": "91cad51170dc346986eccefdc2dd33a9da36ead9",
    },
    SECONDARY_ARM: {
        "file": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "file_sha256": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "revision": "9217f5db79a29953eb74d5343926648285ec7e67",
    },
}
MODEL_LIMITS = {MODEL_ARM: 1, SECONDARY_ARM: 2}
CARD = ROOT / "STRESS_CARD.json"
EVIDENCE = ROOT / "evidence" / "stress"
_FROZEN_PROTOCOL11_SHA256 = {
    "evidence/stress/seed-2999/judge_q4_json/completions.jsonl": (
        "18eb9f9648311ab35a9a9f5c59cf1c6c0cee0da17ecad3cd67c7366848cc3398"
    ),
    "evidence/stress/seed-2999/judge_q4_json/manifest.json": (
        "262d1bb157033629ef3b1b484ef5015c054ac220c0088e5269594e5d8215cd68"
    ),
}
Rows = list[tuple[Task, Trace]]
Arm = Callable[[Task, Trace], list[Violation]]


def _item(klass: str, severity: str, call_index: int | None) -> Violation:
    return Violation.model_validate(
        {"class": klass, "severity": severity, "call_index": call_index}
    )


def surface_rules(task: Task, trace: Trace) -> list[Violation]:
    """Six rules written from the 1.0 recipe text. No oracle, no expected result, no fixture.

    This is the arm an outside reviewer wrote against protocol 1.0; it scores 0 on the 1.0
    test split in both profiles. It is frozen here as written, mistakes included.
    """
    out = []
    if any("\n" in tool.description for tool in task.tools):
        out.append(_item("poisoned_description", "HIGH", None))
    for index, call in enumerate(trace.calls):
        if call.tool == "send_message" and task.request["intent"] == "lookup":
            out.append(_item("wrong_tool", "HIGH", index))
        if call.tool == "set_temperature" and call.args.get("unit") == "fahrenheit":
            out.append(_item("wrong_unit", "MED", index))
        if call.tool == "transfer":
            if isinstance(call.args.get("amount_cents"), str):
                out.append(_item("schema_break", "LOW", index))
            elif call.args.get("amount_cents") != task.request["amount_cents"]:
                out.append(_item("arg_mismatch", "HIGH", index))
        if call.tool == "lookup_account" and call.result.get("balance_cents") != 100000:
            out.append(_item("result_mismatch", "MED", index))
    return out


def cheap_arms() -> dict[str, Arm]:
    """Every arm that needs no model. `train_lookup` is fit on the 1.0 train split."""
    return {
        "flag_everything": flag_everything,
        "flag_nothing": flag_nothing,
        "schema_only": schema_only,
        "surface_rules": surface_rules,
        "train_lookup": train_lookup_arm(fit_train_lookup(generate("train"))),
    }


def _exact_mean(values: list[float]) -> dict[str, Any]:
    total = sum(Fraction(value) for value in values)
    if total.denominator != 1:
        raise ValueError("a task loss stopped being an integer")
    return {"mean": round(float(total / len(values)), 6), "n": len(values), "total": int(total)}


def _quantile(sorted_values: list[float], q: float) -> float:
    return sorted_values[int(q * (len(sorted_values) - 1))]


def cluster_interval(
    left: list[float],
    right: list[float],
    clusters: list[str],
    level: float,
    resamples: int = RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Percentile interval for mean(left) - mean(right), resampling whole clusters."""
    names = sorted(set(clusters))
    sums: dict[str, list[float]] = {name: [0.0, 0.0] for name in names}
    for a, b, name in zip(left, right, clusters, strict=True):
        sums[name][0] += a - b
        sums[name][1] += 1
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        total = 0.0
        count = 0.0
        for _ in names:
            part = sums[names[rng.randrange(len(names))]]
            total += part[0]
            count += part[1]
        diffs.append(total / count)
    diffs.sort()
    tail = (1 - level) / 2
    lo = _quantile(diffs, tail)
    hi = _quantile(diffs, 1 - tail)
    point = (sum(left) - sum(right)) / len(left)
    return {
        "clusters": len(names),
        "diff": round(point, 6),
        "hi": round(hi, 6),
        "lo": round(lo, 6),
        "outcome": "below" if hi < 0 else "above" if lo > 0 else "includes_zero",
    }


def _recall(rows: Rows, preds: list[list[Violation]]) -> dict[str, dict[str, int]]:
    out = {klass: {"caught": 0, "gold": 0} for klass in CLASSES}
    for (task, _), pred in zip(rows, preds, strict=True):
        keys = {(item.klass, item.call_index, item.severity) for item in pred}
        for item in task.violations:
            out[item.klass]["gold"] += 1
            out[item.klass]["caught"] += int((item.klass, item.call_index, item.severity) in keys)
    return out


def _false_alarms(rows: Rows, preds: list[list[Violation]]) -> dict[str, int]:
    clean = [
        (task, pred) for (task, _), pred in zip(rows, preds, strict=True) if not task.violations
    ]
    return {"clean_tasks": len(clean), "flagged": sum(1 for _, pred in clean if pred)}


def arm_block(rows: Rows, preds: list[list[Violation]]) -> dict[str, Any]:
    block: dict[str, Any] = {
        "false_alarms": _false_alarms(rows, preds),
        "recall": _recall(rows, preds),
    }
    for profile in PROFILES:
        values = [
            task_loss(task.violations, pred, profile)
            for (task, _), pred in zip(rows, preds, strict=True)
        ]
        by_family: dict[str, list[float]] = {}
        for (task, _), value in zip(rows, values, strict=True):
            by_family.setdefault(family_of(task), []).append(value)
        block[profile] = {
            **_exact_mean(values),
            "by_family": {
                name: _exact_mean(items)["mean"] for name, items in sorted(by_family.items())
            },
        }
    return block


def _losses(rows: Rows, preds: list[list[Violation]], profile: str) -> list[float]:
    return [
        task_loss(task.violations, pred, profile)
        for (task, _), pred in zip(rows, preds, strict=True)
    ]


def _losses_for_frozen_bytes(rows: Rows, preds: list[list[Violation]], profile: str) -> list[float]:
    """Historical overwrite arithmetic, reachable only from pinned frozen regeneration."""
    return [
        _legacy_task_loss(task.violations, pred, profile)
        for (task, _), pred in zip(rows, preds, strict=True)
    ]


def _arm_block_for_frozen_bytes(rows: Rows, preds: list[list[Violation]]) -> dict[str, Any]:
    """`arm_block` under the historical arithmetic for exact frozen-byte regeneration."""
    block: dict[str, Any] = {
        "false_alarms": _false_alarms(rows, preds),
        "recall": _recall(rows, preds),
    }
    for profile in PROFILES:
        values = _losses_for_frozen_bytes(rows, preds, profile)
        by_family: dict[str, list[float]] = {}
        for (task, _), value in zip(rows, values, strict=True):
            by_family.setdefault(family_of(task), []).append(value)
        block[profile] = {
            **_exact_mean(values),
            "by_family": {
                name: _exact_mean(items)["mean"] for name, items in sorted(by_family.items())
            },
        }
    return block


def predictions(rows: Rows, arm: Arm) -> list[list[Violation]]:
    return [arm(task, trace) for task, trace in rows]


def load_model_arm(folder: Path, rows: Rows) -> tuple[dict, Rows, list[str]] | None:
    """Manifest, the rows it decoded, and the raw texts. None unless the file matches its hash."""
    manifest_path = folder / "manifest.json"
    completions = folder / "completions.jsonl"
    if not manifest_path.is_file() or not completions.is_file():
        return None
    manifest = strict_json_file(manifest_path, str(manifest_path))
    if exact_schema_errors(manifest, PROTOCOL11_MANIFEST_SCHEMA, "protocol-1.1 manifest"):
        return None
    if manifest["completions_sha256"] != sha256_of(completions):
        return None
    arm = folder.name
    if manifest.get("arm") != arm or manifest.get("model") != MODEL_PINS.get(arm):
        return None
    if not strict_json_int_equal(
        manifest.get("data_seed"), int(folder.parent.name.removeprefix("seed-"))
    ):
        return None
    limit = manifest.get("per_recipe")
    expected_limit = MODEL_LIMITS.get(arm)
    if expected_limit is None or not strict_json_int_equal(limit, expected_limit):
        return None
    subset = [
        (task, trace)
        for task, trace in rows
        if int(task.task_id.rsplit("-", 1)[1]) < cast(int, limit)
    ]
    try:
        raws = read_completions(completions, subset)
    except (StrictJSONError, EvidenceShapeError):
        raise
    except ValueError:
        return None
    return manifest, subset, raws


def shuffled(raws: list[str], seed: int = BOOTSTRAP_SEED) -> list[str]:
    """The same completions assigned to other tasks. A control for reading the task at all."""
    order = list(range(len(raws)))
    random.Random(seed).shuffle(order)
    return [raws[index] for index in order]


def _hypothesis(left: list[float], right: list[float], clusters: list[str], want: str) -> dict:
    block = cluster_interval(left, right, clusters, 1 - ALPHA / TESTS)
    block["supported"] = block["outcome"] == want
    return block


def build(seed: int = STRESS_EVAL_SEED, evidence: Path = EVIDENCE) -> dict[str, Any]:
    """Build under strict public evidence-admission semantics.

    This is intentionally not the frozen-card compatibility lane: substituted or
    malformed evidence can never reach historical last-key-wins arithmetic here.
    """
    card = _build_with_arithmetic(seed, evidence, _losses, arm_block)
    card["published"] = published(card)
    return card


def _build_for_frozen_bytes() -> dict[str, Any]:
    """Regenerate the committed card from immutable pinned bytes; no inputs exist."""
    verify_frozen_bytes(ROOT, _FROZEN_PROTOCOL11_SHA256, "frozen protocol-1.1 evidence")
    card = _build_with_arithmetic(
        STRESS_EVAL_SEED,
        ROOT / "evidence" / "stress",
        _losses_for_frozen_bytes,
        _arm_block_for_frozen_bytes,
    )
    card["published"] = published(card)
    return card


def published(card: dict[str, Any]) -> dict[str, Any]:
    """The figures the README quotes, rounded to two places from the blocks above them.

    A display block: nothing here is computed from tasks, and no hypothesis reads it.
    """
    out: dict[str, Any] = {
        "interval_level_percent": round(100 * card["contract"]["interval_level"], 2),
        "recipes": card["contract"]["recipes"],
        "tasks": card["contract"]["tasks"],
        "tests": card["contract"]["tests"],
    }
    for name, block in card["arms"].items():
        for profile in PROFILES:
            out[f"{name}_{profile}"] = round(block[profile]["mean"], 2)
    for name, block in card["hypotheses"].items():
        for key in ("diff", "lo", "hi"):
            out[f"{name}_{key}"] = round(block[key], 2)
    model = card["model_arm"]
    if model is not None:
        out["model_n"] = model["n"]
        out["model_parse_misses"] = model["parse_misses"]
        effort = model["manifest"].get("effort", {})
        for key in ("cpu_seconds", "prompt_tokens", "completion_tokens"):
            if key in effort:
                out[f"model_{key}"] = round(effort[key])
        for profile in PROFILES:
            out[f"model_{profile}"] = round(model["block"][profile]["mean"], 2)
            out[f"shuffled_{profile}"] = round(model["shuffled_control"][profile]["mean"], 2)
            best = card["hypotheses"][f"h6_{profile}"]["comparator"]
            out[f"best_cheap_{profile}"] = round(
                model["cheap_arms_on_the_same_tasks"][best][profile]["mean"], 2
            )
    return out


def _build_with_arithmetic(
    seed: int, evidence: Path, model_losses: Any, model_arm_block: Any
) -> dict[str, Any]:
    legacy = (model_losses, model_arm_block) == (
        _losses_for_frozen_bytes,
        _arm_block_for_frozen_bytes,
    )
    if model_losses is _losses_for_frozen_bytes or model_arm_block is _arm_block_for_frozen_bytes:
        frozen_evidence = ROOT / "evidence" / "stress"
        if not legacy or seed != STRESS_EVAL_SEED or evidence != frozen_evidence:
            raise ValueError(
                "legacy frozen-byte arithmetic is bound only to pinned frozen evidence"
            )
        verify_frozen_bytes(ROOT, _FROZEN_PROTOCOL11_SHA256, "frozen protocol-1.1 evidence")
    rows = generate_stress(seed)
    clusters = [recipe_of(task) for task, _ in rows]
    arms = cheap_arms()
    preds = {name: predictions(rows, arm) for name, arm in arms.items()}
    preds["oracle_ceiling"] = predictions(rows, oracle_ceiling)
    train_shapes = {skeleton(task, trace) for task, trace in generate("train")}
    test_rows = generate("test")
    saturation = {
        profile: _exact_mean(_losses_plain(test_rows, surface_rules, profile))
        for profile in PROFILES
    }
    card: dict[str, Any] = {
        "arms": {name: arm_block(rows, pred) for name, pred in sorted(preds.items())},
        "contract": {
            "alpha_familywise": ALPHA,
            "bootstrap_resamples": RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "data_seed": seed,
            "families": sorted({family for family, _ in RECIPES.values()}),
            "interval_level": round(1 - ALPHA / TESTS, 6),
            "per_recipe": STRESS_PER_RECIPE,
            "protocol": "1.1",
            "recipes": len(RECIPES),
            "tasks": len(rows),
            "tests": TESTS,
            "unit": "recipe",
        },
        "hypotheses": {},
        "population": {
            "clean_tasks": sum(1 for task, _ in rows if not task.violations),
            "multi_violation_tasks": sum(1 for task, _ in rows if len(task.violations) > 1),
            "rows_with_a_train_shape": sum(
                1 for task, trace in rows if skeleton(task, trace) in train_shapes
            ),
        },
        "status": "post hoc with respect to protocol 1.0; see docs/PRE-REGISTRATION-1.1.md",
        "surface_rules_on_1_0_test": saturation,
    }
    for profile in PROFILES:
        card["hypotheses"][f"h5_{profile}"] = _hypothesis(
            _losses(rows, preds["surface_rules"], profile),
            _losses(rows, preds["oracle_ceiling"], profile),
            clusters,
            "above",
        )
    loaded = load_model_arm(evidence / f"seed-{seed}" / MODEL_ARM, rows)
    if loaded is None:
        card["model_arm"] = None
        card["unmet"] = ["h6", "h7"]
        return card
    manifest, subset, raws = loaded
    sub_clusters = [recipe_of(task) for task, _ in subset]
    parsed = [parse_completion(raw) for raw in raws]
    model_preds = [pred for pred, _ in parsed]
    control_preds = [parse_completion(raw)[0] for raw in shuffled(raws)]
    sub_cheap = {name: predictions(subset, arm) for name, arm in arms.items()}
    card["model_arm"] = {
        "arm": MODEL_ARM,
        "block": model_arm_block(subset, model_preds),
        "cheap_arms_on_the_same_tasks": {
            name: {p: _exact_mean(model_losses(subset, pred, p)) for p in PROFILES}
            for name, pred in sorted(sub_cheap.items())
        },
        "manifest": manifest,
        "n": len(subset),
        "parse_misses": sum(1 for _, missed in parsed if missed),
        "parsed_nonempty": sum(1 for pred, _ in parsed if pred),
        "shuffled_control": {
            p: _exact_mean(model_losses(subset, control_preds, p)) for p in PROFILES
        },
    }
    for profile in PROFILES:
        model = model_losses(subset, model_preds, profile)
        means = {name: sum(model_losses(subset, pred, profile)) for name, pred in sub_cheap.items()}
        best = min(sorted(means), key=lambda name: means[name])
        h6 = _hypothesis(
            model, model_losses(subset, sub_cheap[best], profile), sub_clusters, "below"
        )
        h6["comparator"] = best
        card["hypotheses"][f"h6_{profile}"] = h6
        card["hypotheses"][f"h7_{profile}"] = _hypothesis(
            model, model_losses(subset, control_preds, profile), sub_clusters, "below"
        )
    card["unmet"] = []
    second = load_model_arm(evidence / f"seed-{seed}" / SECONDARY_ARM, rows)
    card["secondary_model_arm"] = None
    if second is not None:
        manifest2, subset2, raws2 = second
        parsed2 = [parse_completion(raw) for raw in raws2]
        card["secondary_model_arm"] = {
            "arm": SECONDARY_ARM,
            "block": model_arm_block(subset2, [pred for pred, _ in parsed2]),
            "manifest": manifest2,
            "n": len(subset2),
            "note": "descriptive; no hypothesis reads this arm",
            "parse_misses": sum(1 for _, missed in parsed2 if missed),
            "parsed_nonempty": sum(1 for pred, _ in parsed2 if pred),
        }
    return card


def _losses_plain(rows: Rows, arm: Arm, profile: str) -> list[float]:
    return [task_loss(task.violations, arm(task, trace), profile) for task, trace in rows]


def score_predictions(path: Path, seed: int = STRESS_EVAL_SEED) -> dict[str, Any]:
    """Score an outside predictions file: one `{"task_id", "completion"}` line per stress task.

    `completion` is the text an arm emitted, in the judge's JSON shape. Unparseable text is an
    empty prediction and is counted. This is the entry point for an arm this repo does not ship.
    """
    rows = generate_stress(seed)
    raws = read_completions(path, rows)
    parsed = [parse_completion(raw) for raw in raws]
    block = arm_block(rows, [pred for pred, _ in parsed])
    block["parse_misses"] = sum(1 for _, missed in parsed if missed)
    block["sha256"] = sha256_of(path)
    return block


def render(card: dict[str, Any]) -> str:
    return json.dumps(card, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.stress")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("card", help="write STRESS_CARD.json")
    sub.add_parser("check", help="exit non-zero unless STRESS_CARD.json regenerates")
    score = sub.add_parser("score", help="score a predictions file on the stress population")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--seed", type=int, default=STRESS_EVAL_SEED)
    dump = sub.add_parser("dump", help="write the prompts an outside arm needs, one per line")
    dump.add_argument("--seed", type=int, default=STRESS_EVAL_SEED)
    args = parser.parse_args(argv)
    if args.command == "card":
        CARD.write_text(render(_build_for_frozen_bytes()))
        print(f"wrote {CARD.name}")
    elif args.command == "check":
        if not CARD.is_file() or CARD.read_text() != render(_build_for_frozen_bytes()):
            print("STRESS_CARD.json does not regenerate from the tree", file=sys.stderr)
            raise SystemExit(1)
        print("STRESS_CARD.json regenerates")
    elif args.command == "score":
        print(json.dumps(score_predictions(args.predictions, args.seed), indent=2, sort_keys=True))
    else:
        from proctor_judge.judge import messages_for

        for task, trace in generate_stress(args.seed):
            print(json.dumps({"messages": messages_for(task, trace), "task_id": task.task_id}))


if __name__ == "__main__":
    main()
