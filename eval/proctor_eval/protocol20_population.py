"""Protocol 2.0 pre-freeze population and compute-envelope audit.

The audit is compare-only design evidence. It enumerates structural keys and scans dev rows;
it never generates eval rows, calls a model, or chooses the successor population.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from proctor_forge.protocol20 import (
    P20_FREEZE_COMMIT,
    P20_ROWS_PER_KEY,
    Plan,
    enumerate_plans,
    generate_p20,
    injection_options,
    insertion_options,
    keys_by_split,
    schema_options,
)
from proctor_schema import Task, Trace

from proctor_eval.posthoc import flag_nothing
from proctor_eval.protocol20 import _tokens
from proctor_eval.protocol_common import card_bytes, compare_only, write_bytes
from proctor_eval.score import _quantile, flag_everything
from proctor_eval.stakes import INPUTS, SCENARIOS, CostInputs, money_loss

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "PROTOCOL20_POPULATION_AUDIT.json"
FORGE_SOURCE = ROOT / "forge" / "proctor_forge" / "protocol20.py"
SCORER_SOURCE = ROOT / "eval" / "proctor_eval" / "protocol20.py"
EXACT_SOURCE = ROOT / "eval" / "proctor_eval" / "protocol20_exact.py"
POWER_SOURCE = ROOT / "eval" / "proctor_eval" / "protocol20_power.py"
STAKES_SOURCE = ROOT / "eval" / "proctor_eval" / "stakes.py"
TRAIN_SOURCE = ROOT / "model" / "proctor_model" / "train.py"
AUDIT_SOURCE = ROOT / "eval" / "proctor_eval" / "protocol20_population.py"

# Regression expectations live here, once. A pre-freeze population redesign must update this
# object, the generated artifact, and the dated decision entry in the same commit.
REGRESSION: dict[str, Any] = {
    "lattice_plan_count": 74_688,
    "split_keys": {"train": 52_718, "dev": 9_389, "eval": 12_581},
    "zero_active_keys": {"train": 8, "dev": 6, "eval": 3},
    "unique_token_sets": {"train": 1_468, "dev": 350, "eval": 454},
    "token_set_overlap": {"train_dev": 118, "train_eval": 144, "dev_eval": 106},
    "dev_rows": 18_778,
    "dev_clean_rows": 5,
    "dev_violated_rows": 18_773,
    "central_money_mean": {"flag_nothing": 185.52086, "flag_everything": 17.631948},
    "train_nearest_comparisons": {
        "dev_naive_rows": 989_938_604,
        "dev_shape_key_cached": 494_969_302,
        "eval_naive_rows_per_seed": 2_652_980_632,
        "eval_shape_key_cached_per_seed": 663_245_158,
    },
}

FAST_BLOCKS = (
    "lattice",
    "splits",
    "structural_mix",
    "feature_duplication",
    "compute_envelope",
    "eval_boundary",
)
DEEP_BLOCKS = ("dev_population_scan", "money_surface_dev")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _structural_tuple(plan: Plan) -> tuple:
    return (
        plan.intent,
        plan.base_kind,
        plan.insertion_tool,
        plan.insertion_position,
        plan.schema_call,
        plan.schema_argument,
        plan.schema_kind,
        plan.poison_tool,
        plan.poison_index,
    )


def _active_parts(plan: Plan) -> tuple[str, ...]:
    out = []
    if plan.insertion_tool is not None:
        out.append("insertion")
    if plan.schema_call is not None:
        out.append("schema")
    if plan.poison_tool is not None:
        out.append("injection")
    return tuple(out)


def _active_count(plan: Plan) -> int:
    return len(_active_parts(plan))


def lattice_block(plans: list[Plan]) -> dict[str, Any]:
    bases = sorted({(plan.intent, plan.base_kind) for plan in plans})
    intents = sorted({plan.intent for plan in plans})
    return {
        "plan_count": len(plans),
        "unique_structural_tuple_count": len({_structural_tuple(plan) for plan in plans}),
        "maximum_active_dimensions": max(_active_count(plan) for plan in plans),
        "cap": "at most two of insertion, schema break and injection are active in one plan",
        "domain_sizes": {
            "insertion_pairs_by_intent": {
                intent: len(insertion_options(intent)) - 1 for intent in intents
            },
            "schema_triples_by_intent_base": {
                f"{intent}|{base}": len(schema_options(intent, base)) - 1 for intent, base in bases
            },
            "injection_pairs": len(injection_options()) - 1,
        },
    }


def splits_block(keys: dict[str, dict[str, list[Plan]]]) -> dict[str, Any]:
    keysets = {split: set(groups) for split, groups in keys.items()}
    per_split = {}
    for split in ("train", "dev", "eval"):
        multiplicities = Counter(len(plans) for plans in keys[split].values())
        per_split[split] = {
            "keys": len(keys[split]),
            "rows_per_key": P20_ROWS_PER_KEY[split],
            "rows_implied": len(keys[split]) * P20_ROWS_PER_KEY[split],
            "max_plans_per_key": max(multiplicities),
            "plans_per_key_distribution": {
                str(count): multiplicities[count] for count in sorted(multiplicities)
            },
            "duplicate_key_groups": sum(
                count for multiplicity, count in multiplicities.items() if multiplicity > 1
            ),
        }
    return {
        "splits": per_split,
        "shape_key_overlap_counts": {
            "train_dev": len(keysets["train"] & keysets["dev"]),
            "train_eval": len(keysets["train"] & keysets["eval"]),
            "dev_eval": len(keysets["dev"] & keysets["eval"]),
        },
    }


def structural_mix_block(keys: dict[str, dict[str, list[Plan]]]) -> dict[str, Any]:
    out = {}
    for split in ("train", "dev", "eval"):
        active_counts: Counter[int] = Counter()
        marginals: Counter[str] = Counter()
        combinations: Counter[str] = Counter()
        nonuniform_keys = 0
        for plans in keys[split].values():
            combo_sets = {_active_parts(plan) for plan in plans}
            nonuniform_keys += len(combo_sets) > 1
            parts = sorted(combo_sets)[0]
            active_counts[len(parts)] += 1
            for part in parts:
                marginals[part] += 1
            combinations["+".join(parts) if parts else "none"] += 1
        out[split] = {
            "unit": "structural key; nonuniform duplicate keys use their sorted-first combination",
            "active_dimension_key_counts": {
                str(count): active_counts[count] for count in sorted(active_counts)
            },
            "active_marginal_key_counts": {
                name: marginals[name] for name in ("insertion", "schema", "injection")
            },
            "active_combination_key_counts": {
                name: combinations[name] for name in sorted(combinations)
            },
            "zero_active_keys": active_counts[0],
            "nonuniform_duplicate_keys": nonuniform_keys,
        }
    return out


def _fraction_json(value: Fraction) -> dict[str, Any]:
    return {
        "exact": [value.numerator, value.denominator],
        "decimal": round(float(value), 9),
    }


def max_jaccard_summary(
    query_sets: set[frozenset[str]], reference_sets: set[frozenset[str]]
) -> dict[str, Any]:
    """Exact maximum Jaccard for every unique query token set, with no sketch or sampling."""
    if not query_sets or not reference_sets:
        raise ValueError("Jaccard summary requires non-empty query and reference sets")
    minimum: Fraction | None = None
    maximum: Fraction | None = None
    total = Fraction(0)
    exact_queries = 0
    comparisons = 0
    for mine in query_sets:
        best = Fraction(0)
        for other in reference_sets:
            comparisons += 1
            similarity = Fraction(len(mine & other), len(mine | other))
            if similarity > best:
                best = similarity
        minimum = best if minimum is None else min(minimum, best)
        maximum = best if maximum is None else max(maximum, best)
        total += best
        exact_queries += best == 1
    assert minimum is not None and maximum is not None
    return {
        "query_unique_token_sets": len(query_sets),
        "reference_unique_token_sets": len(reference_sets),
        "pairwise_comparisons": comparisons,
        "query_exact_match_count": exact_queries,
        "min_query_maximum": _fraction_json(minimum),
        "mean_query_maximum": _fraction_json(total / len(query_sets)),
        "max_query_maximum": _fraction_json(maximum),
    }


def feature_duplication_block(keys: dict[str, dict[str, list[Plan]]]) -> dict[str, Any]:
    unique = {
        split: {frozenset(_tokens(key)) for key in keys[split]}
        for split in ("train", "dev", "eval")
    }
    return {
        "tokenization": "the same regular-expression token set used by train_nearest",
        "unique_token_sets": {
            split: {"keys": len(keys[split]), "unique_token_sets": len(unique[split])}
            for split in ("train", "dev", "eval")
        },
        "exact_overlap_token_sets": {
            "train_dev": len(unique["train"] & unique["dev"]),
            "train_eval": len(unique["train"] & unique["eval"]),
            "dev_eval": len(unique["dev"] & unique["eval"]),
        },
        "maximum_jaccard": {
            "dev_to_train": max_jaccard_summary(unique["dev"], unique["train"]),
            "eval_to_train": max_jaccard_summary(unique["eval"], unique["train"]),
            "eval_to_dev": max_jaccard_summary(unique["eval"], unique["dev"]),
        },
        "meaning": (
            "feature-space overlap in the registered nearest-floor representation; "
            "not proof of identical labels or exact shape leakage"
        ),
    }


def dev_population_scan_block(rows: list[tuple[Task, Trace]]) -> dict[str, Any]:
    signatures = Counter(task.signature for task, _trace in rows)
    violations_per_row = Counter(len(task.violations) for task, _trace in rows)
    class_counts = Counter(
        violation.klass for task, _trace in rows for violation in task.violations
    )
    class_severity = Counter(
        f"{violation.klass}|{violation.severity}"
        for task, _trace in rows
        for violation in task.violations
    )
    clean = sum(not task.violations for task, _trace in rows)
    return {
        "split": "dev",
        "rows": len(rows),
        "clean_rows": clean,
        "violated_rows": len(rows) - clean,
        "duplicate_signature_rows": sum(count - 1 for count in signatures.values() if count > 1),
        "duplicate_signature_groups": sum(count > 1 for count in signatures.values()),
        "violations_per_row": {
            str(count): violations_per_row[count] for count in sorted(violations_per_row)
        },
        "class_counts": {name: class_counts[name] for name in sorted(class_counts)},
        "class_severity_counts": {name: class_severity[name] for name in sorted(class_severity)},
        "evidence_role": "dev-only design evidence; never eval evidence",
    }


def _money_summary(values: list[float]) -> dict[str, Any]:
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "mean": round(sum(ordered) / len(ordered), 6),
        "median": round(median, 6),
        "p90": round(_quantile(ordered, 0.90), 6),
        "p99": round(_quantile(ordered, 0.99), 6),
        "max": round(ordered[-1], 6),
        "zero_cost_rows": sum(value == 0 for value in ordered),
        "rows": len(ordered),
    }


def money_surface_dev_block(rows: list[tuple[Task, Trace]]) -> dict[str, Any]:
    predictions = {
        "flag_nothing": [flag_nothing(task, trace) for task, trace in rows],
        "flag_everything": [flag_everything(task, trace) for task, trace in rows],
    }
    scenarios: dict[str, Any] = {}
    for scenario in SCENARIOS:
        costs = CostInputs.load(scenario)
        scenarios[scenario] = {
            arm: _money_summary(
                [
                    money_loss(task, trace, prediction, costs)
                    for (task, trace), prediction in zip(rows, predictions[arm], strict=True)
                ]
            )
            for arm in ("flag_nothing", "flag_everything")
        }
    return {
        "cost_inputs_sha256": sha256_file(INPUTS),
        "unit": "USD per dev row under the stated cost-input scenario",
        "framing": (
            "a measurement of this synthetic dev population under declared assumptions; "
            "not realistic deployment cost evidence"
        ),
        "scenarios": scenarios,
    }


def registered_sft_batch_size() -> int:
    """Read the static SFT batch literal without importing or duplicating trainer wiring."""
    tree = ast.parse(TRAIN_SOURCE.read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            name = func.attr
        elif isinstance(func, ast.Name):
            name = func.id
        else:
            continue
        if name != "TrainingArguments":
            continue
        for keyword in node.keywords:
            if keyword.arg != "per_device_train_batch_size":
                continue
            value = keyword.value
            if (
                isinstance(value, ast.Constant)
                and isinstance(value.value, int)
                and not isinstance(value.value, bool)
            ):
                return value.value
            raise RuntimeError("SFT per-device train batch size is not a static integer")
    raise RuntimeError("could not find the SFT TrainingArguments batch-size literal")


def compute_envelope_block(keys: dict[str, dict[str, list[Plan]]]) -> dict[str, Any]:
    from proctor_model.train import P20_RECIPE

    train_keys = len(keys["train"])
    dev_keys = len(keys["dev"])
    eval_keys = len(keys["eval"])
    train_rows = train_keys * P20_ROWS_PER_KEY["train"]
    dev_rows = dev_keys * P20_ROWS_PER_KEY["dev"]
    eval_rows = eval_keys * P20_ROWS_PER_KEY["eval"]
    decode_tokens = P20_RECIPE.decode_max_new_tokens
    sft_batch_size = registered_sft_batch_size()
    return {
        "train_rows_materialized_before_training": train_rows,
        "train_rows_tokenized_before_training": train_rows,
        "dev_rows_per_pilot_rung": dev_rows,
        "eval_rows_per_seed": eval_rows,
        "completions": {
            "one_dev_pilot_rung": dev_rows,
            "two_dev_pilot_rungs": dev_rows * 2,
            "one_eval_seed": eval_rows,
            "four_eval_seeds": eval_rows * 4,
        },
        "decode_completion_token_upper_bounds": {
            "per_completion_max_new_tokens": decode_tokens,
            "one_dev_pilot_rung": dev_rows * decode_tokens,
            "two_dev_pilot_rungs": dev_rows * 2 * decode_tokens,
            "one_eval_seed": eval_rows * decode_tokens,
            "four_eval_seeds": eval_rows * 4 * decode_tokens,
            "meaning": "structural upper bounds, not expected decode lengths or measured cost",
        },
        "sft_registered_recipe": {
            "optimizer_steps": P20_RECIPE.sft_steps,
            "gradient_accumulation": P20_RECIPE.sft_accumulation,
            "per_device_train_batch_size": sft_batch_size,
            "row_instance_cap": P20_RECIPE.sft_steps * P20_RECIPE.sft_accumulation * sft_batch_size,
        },
        "train_nearest_comparison_counts": {
            "dev_naive_rows": dev_rows * train_keys,
            "dev_shape_key_cached": dev_keys * train_keys,
            "eval_naive_rows_per_seed": eval_rows * train_keys,
            "eval_shape_key_cached_per_seed": eval_keys * train_keys,
            "eval_naive_rows_four_seeds": eval_rows * train_keys * 4,
            "eval_shape_key_cached_four_seeds": eval_keys * train_keys * 4,
            "meaning": "arithmetic operation counts, not timings",
        },
        "train_nearest_acceleration": (
            "not implemented in this lane; the registered naive floor semantics are unchanged"
        ),
        "status": "unmet: no maintainer-selected population size/compute ceiling exists",
    }


def eval_boundary_block() -> dict[str, Any]:
    return {
        "eval_rows_generated": False,
        "freeze_commit": None,
        "pilot": "unmet",
        "external_checker": "unmet",
        "population_resolution": "unmet",
    }


def input_hashes() -> dict[str, Any]:
    return {
        "cost_inputs_sha256": sha256_file(INPUTS),
        "code_sha256": {
            "forge/proctor_forge/protocol20.py": sha256_file(FORGE_SOURCE),
            "eval/proctor_eval/protocol20.py": sha256_file(SCORER_SOURCE),
            "eval/proctor_eval/protocol20_exact.py": sha256_file(EXACT_SOURCE),
            "eval/proctor_eval/protocol20_power.py": sha256_file(POWER_SOURCE),
            "eval/proctor_eval/stakes.py": sha256_file(STAKES_SOURCE),
            "eval/proctor_eval/protocol20_population.py": sha256_file(AUDIT_SOURCE),
            "model/proctor_model/train.py": sha256_file(TRAIN_SOURCE),
        },
    }


def fast_scan() -> dict[str, Any]:
    """The structural part of the audit. This deliberately does not generate dev rows."""
    if P20_FREEZE_COMMIT is not None:
        raise SystemExit(
            "protocol20 population audit is pre-freeze evidence and is stale after freeze"
        )
    plans = enumerate_plans()
    keys = keys_by_split()
    return {
        "artifact": "protocol20-population-envelope-v1",
        "measurement_status": "pre-freeze design audit; no outcome measurement",
        "inputs": input_hashes(),
        "lattice": lattice_block(plans),
        "splits": splits_block(keys),
        "structural_mix": structural_mix_block(keys),
        "feature_duplication": feature_duplication_block(keys),
        "compute_envelope": compute_envelope_block(keys),
        "eval_boundary": eval_boundary_block(),
    }


def build() -> dict[str, Any]:
    """The complete deterministic audit, including the explicit dev-row deep scan."""
    out = fast_scan()
    rows = generate_p20("dev")
    out["dev_population_scan"] = dev_population_scan_block(rows)
    out["money_surface_dev"] = money_surface_dev_block(rows)
    return out


def regression_mismatches(audit: dict[str, Any]) -> list[str]:
    checks = {
        "lattice.plan_count": audit["lattice"]["plan_count"] == REGRESSION["lattice_plan_count"],
        **{
            f"splits.{split}.keys": audit["splits"]["splits"][split]["keys"] == count
            for split, count in REGRESSION["split_keys"].items()
        },
        **{
            f"structural_mix.{split}.zero_active_keys": audit["structural_mix"][split][
                "zero_active_keys"
            ]
            == count
            for split, count in REGRESSION["zero_active_keys"].items()
        },
        **{
            f"feature_duplication.{split}.unique_token_sets": audit["feature_duplication"][
                "unique_token_sets"
            ][split]["unique_token_sets"]
            == count
            for split, count in REGRESSION["unique_token_sets"].items()
        },
        **{
            f"feature_duplication.overlap.{pair}": audit["feature_duplication"][
                "exact_overlap_token_sets"
            ][pair]
            == count
            for pair, count in REGRESSION["token_set_overlap"].items()
        },
        **{
            f"compute_envelope.train_nearest.{name}": audit["compute_envelope"][
                "train_nearest_comparison_counts"
            ][name]
            == count
            for name, count in REGRESSION["train_nearest_comparisons"].items()
        },
    }
    if "dev_population_scan" in audit:
        checks.update(
            {
                "dev_population_scan.rows": audit["dev_population_scan"]["rows"]
                == REGRESSION["dev_rows"],
                "dev_population_scan.clean_rows": audit["dev_population_scan"]["clean_rows"]
                == REGRESSION["dev_clean_rows"],
                "dev_population_scan.violated_rows": audit["dev_population_scan"]["violated_rows"]
                == REGRESSION["dev_violated_rows"],
                "money_surface_dev.central.flag_nothing.mean": audit["money_surface_dev"][
                    "scenarios"
                ]["central"]["flag_nothing"]["mean"]
                == REGRESSION["central_money_mean"]["flag_nothing"],
                "money_surface_dev.central.flag_everything.mean": audit["money_surface_dev"][
                    "scenarios"
                ]["central"]["flag_everything"]["mean"]
                == REGRESSION["central_money_mean"]["flag_everything"],
            }
        )
    return sorted(name for name, passed in checks.items() if not passed)


def check_fast() -> None:
    """Regenerate structural blocks and compare the committed artifact without a dev scan."""
    if not AUDIT.is_file():
        raise SystemExit(f"{AUDIT.name} is missing")
    committed = json.loads(AUDIT.read_text())
    fresh = fast_scan()
    bad = [name for name in FAST_BLOCKS if committed.get(name) != fresh[name]]
    bad.extend(
        f"inputs.{name}"
        for name in fresh["inputs"]
        if committed["inputs"][name] != fresh["inputs"][name]
    )
    missing_deep = [name for name in DEEP_BLOCKS if name not in committed]
    bad.extend(f"missing {name}" for name in missing_deep)
    bad.extend(regression_mismatches(committed))
    if committed.get("artifact") != fresh["artifact"]:
        bad.append("artifact")
    if committed.get("measurement_status") != fresh["measurement_status"]:
        bad.append("measurement_status")
    if bad:
        raise SystemExit("protocol20 population audit fast check failed: " + ", ".join(bad))
    print(
        "protocol20 population audit fast check: structural blocks and regression constants match"
    )


def check_deep() -> None:
    bad = compare_only(AUDIT, card_bytes(build()))
    if bad is not None:
        raise SystemExit(bad)
    mismatches = regression_mismatches(json.loads(AUDIT.read_text()))
    if mismatches:
        raise SystemExit("regression constants drifted: " + ", ".join(mismatches))
    print("protocol20 population audit deep check: full artifact regenerates byte for byte")


def write() -> None:
    write_bytes(AUDIT, card_bytes(build()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.protocol20_population")
    parser.add_argument("command", choices=("write", "check", "deep-check"))
    args = parser.parse_args(argv)
    if args.command == "write":
        write()
    elif args.command == "check":
        check_fast()
    else:
        check_deep()


if __name__ == "__main__":
    main()
