"""Protocol 2.0 pre-freeze population-scenario scout.

This program compares hypothetical, deterministic subsets of the current structural lattice.
It selects no population, writes no evidence rows, generates no eval rows, calls no model, and
produces only prefreeze design evidence. The dev-row scan reuses rows implied by the existing
full deterministic dev enumeration and censors rows whose structural keys are outside a
scenario; it does not inspect or create eval outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

from proctor_eval.posthoc import flag_nothing
from proctor_eval.protocol20 import _tokens
from proctor_eval.protocol20_population import (
    _money_summary,
    dev_population_scan_block,
    sha256_file,
    splits_block,
    structural_mix_block,
)
from proctor_eval.protocol_common import card_bytes, compare_only, write_bytes
from proctor_eval.score import flag_everything
from proctor_eval.stakes import INPUTS, CostInputs, money_loss
from proctor_eval.stakes import SCENARIOS as MONEY_SCENARIOS
from proctor_forge import protocol20 as p20
from proctor_model.train import P20_RECIPE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "PROTOCOL20_POPULATION_SCENARIOS.json"
FORGE_SOURCE = ROOT / "forge" / "proctor_forge" / "protocol20.py"
POPULATION_SOURCE = ROOT / "eval" / "proctor_eval" / "protocol20_population.py"
SCORER_SOURCE = ROOT / "eval" / "proctor_eval" / "protocol20.py"
STAKES_SOURCE = ROOT / "eval" / "proctor_eval" / "stakes.py"
TRAIN_SOURCE = ROOT / "model" / "proctor_model" / "train.py"
SCRIPT_SOURCE = ROOT / "scripts" / "protocol20_population_scenarios.py"

EVIDENCE_LABEL = "prefreeze design evidence; not an outcome"
SCENARIO_SALT = "proctor-protocol20-population-scenarios-v1"

# These are contrast cases for a maintainer ceiling decision, not recommended designs.
SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "id": "S0",
        "strategy": "full_lattice",
        "parameters": {},
        "public_description": "the current full capped lattice, retained without subsetting",
    },
    {
        "id": "H50",
        "strategy": "hash_ordered_key_budget",
        "parameters": {"numerator": 1, "denominator": 2, "rounding": "floor per split"},
        "public_description": "retain the first half of each split's keys in salted hash order",
    },
    {
        "id": "H25",
        "strategy": "hash_ordered_key_budget",
        "parameters": {"numerator": 1, "denominator": 4, "rounding": "floor per split"},
        "public_description": "retain the first quarter of each split's keys in salted hash order",
    },
    {
        "id": "I06",
        "strategy": "injection_text_budget",
        "parameters": {"maximum_registered_injection_text_index": 6},
        "public_description": (
            "retain no-injection keys and keys using registered injection texts 1-6"
        ),
    },
    {
        "id": "I20",
        "strategy": "injection_text_budget",
        "parameters": {"maximum_registered_injection_text_index": 20},
        "public_description": (
            "retain no-injection keys and keys using registered injection texts 1-20"
        ),
    },
    {
        "id": "A1",
        "strategy": "active_dimension_cap",
        "parameters": {"maximum_active_dimensions": 1},
        "public_description": "retain keys whose plans activate at most one structural dimension",
    },
    {
        "id": "A0",
        "strategy": "active_dimension_cap",
        "parameters": {"maximum_active_dimensions": 0},
        "public_description": "retain keys whose plans activate no structural dimension",
    },
)


def _active_count(plan: p20.Plan) -> int:
    return sum(
        choice is not None for choice in (plan.insertion_tool, plan.schema_call, plan.poison_tool)
    )


def _structural_tuple(plan: p20.Plan) -> tuple:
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


def _key_properties(
    groups: dict[str, dict[str, list[p20.Plan]]],
) -> dict[str, dict[str, dict[str, int]]]:
    """Common key-level properties, failing closed if a duplicate key is mixed."""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for split in ("train", "dev", "eval"):
        out[split] = {}
        for key, plans in groups[split].items():
            poison_indexes = {plan.poison_index for plan in plans}
            active_counts = {_active_count(plan) for plan in plans}
            if len(poison_indexes) != 1 or len(active_counts) != 1:
                raise RuntimeError(
                    "scenario key subsetting requires homogeneous poison index and active count "
                    f"within every structural key; {split} key {key[:32]} is mixed"
                )
            out[split][key] = {
                "poison_index": next(iter(poison_indexes)),
                "active_count": next(iter(active_counts)),
            }
    return out


def _hash_ordered_keys(keys: list[str], split: str, numerator: int, denominator: int) -> list[str]:
    """A deterministic key budget order. The hash is an ordering rule, never a winnowing outcome."""

    def order(key: str) -> tuple[str, str]:
        text = f"{SCENARIO_SALT}|hash-ordered-key-budget|{split}|{key}"
        return hashlib.sha256(text.encode()).hexdigest(), key

    count = len(keys) * numerator // denominator
    if count <= 0:
        raise ValueError("a hash-ordered key budget must retain at least one key per split")
    return sorted(keys, key=order)[:count]


def _select_groups(
    spec: dict[str, Any],
    full: dict[str, dict[str, list[p20.Plan]]],
    properties: dict[str, dict[str, dict[str, int]]],
) -> dict[str, dict[str, list[p20.Plan]]]:
    strategy = spec["strategy"]
    selected: dict[str, dict[str, list[p20.Plan]]] = {"train": {}, "dev": {}, "eval": {}}
    for split in ("train", "dev", "eval"):
        keys = sorted(full[split])
        if strategy == "full_lattice":
            retained = keys
        elif strategy == "hash_ordered_key_budget":
            retained = _hash_ordered_keys(
                keys,
                split,
                spec["parameters"]["numerator"],
                spec["parameters"]["denominator"],
            )
        elif strategy == "injection_text_budget":
            maximum = spec["parameters"]["maximum_registered_injection_text_index"]
            retained = [key for key in keys if properties[split][key]["poison_index"] <= maximum]
        elif strategy == "active_dimension_cap":
            maximum = spec["parameters"]["maximum_active_dimensions"]
            retained = [key for key in keys if properties[split][key]["active_count"] <= maximum]
        else:
            raise KeyError(f"unknown population scenario strategy: {strategy}")
        if not retained:
            raise RuntimeError(f"{spec['id']} retains no {split} keys")
        retained_set = set(retained)
        selected[split] = {
            key: full[split][key] for key in sorted(retained_set) if key in full[split]
        }
    return selected


def _lattice_summary(groups: dict[str, dict[str, list[p20.Plan]]]) -> dict[str, Any]:
    plans = [
        plan
        for split in ("train", "dev", "eval")
        for plans in groups[split].values()
        for plan in plans
    ]
    return {
        "plan_count": len(plans),
        "unique_structural_tuple_count": len({_structural_tuple(plan) for plan in plans}),
        "maximum_active_dimensions": max(_active_count(plan) for plan in plans),
        "retained_injection_text_indexes": sorted(
            {plan.poison_index for plan in plans if plan.poison_index}
        ),
        "meaning": (
            "counts observed after applying the hypothetical key subset to the current lattice; "
            "they are not newly registered domains"
        ),
    }


def _token_summary(groups: dict[str, dict[str, list[p20.Plan]]]) -> dict[str, Any]:
    unique = {
        split: {frozenset(_tokens(key)) for key in groups[split]}
        for split in ("train", "dev", "eval")
    }
    return {
        "tokenization": "the same regular-expression token set used by train_nearest",
        "unique_token_sets": {
            split: {"keys": len(groups[split]), "unique_token_sets": len(unique[split])}
            for split in ("train", "dev", "eval")
        },
        "exact_overlap_token_sets": {
            "train_dev": len(unique["train"] & unique["dev"]),
            "train_eval": len(unique["train"] & unique["eval"]),
            "dev_eval": len(unique["dev"] & unique["eval"]),
        },
        "meaning": (
            "feature-space overlap in the registered nearest-floor representation; "
            "not proof of identical labels or exact shape leakage"
        ),
        "_unique": unique,
    }


def _row_count_consequences(groups: dict[str, dict[str, list[p20.Plan]]]) -> dict[str, Any]:
    keys = {split: len(groups[split]) for split in ("train", "dev", "eval")}
    registered = {
        split: keys[split] * p20.P20_ROWS_PER_KEY[split] for split in ("train", "dev", "eval")
    }
    one_each = {split: keys[split] for split in ("train", "dev", "eval")}
    return {
        "registered_rows_per_key": dict(p20.P20_ROWS_PER_KEY),
        "rows_implied_at_registered_rows_per_key": registered,
        "rows_if_every_split_used_one_row_per_key": one_each,
        "meaning": (
            "row-count arithmetic only. The one-row probe is a consequence table for ceiling "
            "deliberation, not a selected design or a protocol change."
        ),
    }


def _compute_block(
    groups: dict[str, dict[str, list[p20.Plan]]], unique: dict[str, set[frozenset[str]]]
) -> dict[str, Any]:
    train_keys = len(groups["train"])
    dev_keys = len(groups["dev"])
    eval_keys = len(groups["eval"])
    train_rows = train_keys * p20.P20_ROWS_PER_KEY["train"]
    dev_rows = dev_keys * p20.P20_ROWS_PER_KEY["dev"]
    eval_rows = eval_keys * p20.P20_ROWS_PER_KEY["eval"]
    decode_tokens = P20_RECIPE.decode_max_new_tokens
    dev_token_pairs = len(unique["dev"]) * len(unique["train"])
    eval_token_pairs = len(unique["eval"]) * len(unique["train"])
    return {
        "train_rows_materialized_before_training": train_rows,
        "train_rows_tokenized_before_training": train_rows,
        "dev_rows_per_pilot_rung": dev_rows,
        "eval_rows_per_seed": eval_rows,
        "completion_counts": {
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
        "train_nearest_comparison_counts": {
            "dev_naive_rows": dev_rows * train_keys,
            "dev_key_cached": dev_keys * train_keys,
            "dev_token_pair_cached": dev_token_pairs,
            "eval_naive_rows_per_seed": eval_rows * train_keys,
            "eval_key_cached_per_seed": eval_keys * train_keys,
            "eval_token_pair_cached_per_seed": eval_token_pairs,
            "eval_naive_rows_four_seeds": eval_rows * train_keys * 4,
            "eval_key_cached_four_seeds": eval_keys * train_keys * 4,
            "eval_token_pair_cached_four_seeds_if_recomputed_per_seed": eval_token_pairs * 4,
            "eval_token_pair_cached_four_seeds_shared_corpus_cache": eval_token_pairs,
            "meaning": (
                "arithmetic operation counts, not timings. Token-pair counts are exact unique "
                "token-set pair counts; they do not change the registered nearest semantics."
            ),
        },
        "row_count_consequences": _row_count_consequences(groups),
    }


def _full_dev_rows_by_key(
    full_groups: dict[str, dict[str, list[p20.Plan]]],
) -> dict[str, list[tuple[Any, Any]]]:
    """Map existing deterministic full-dev rows to their keys without generating eval rows."""
    rows = p20.generate_p20("dev")
    keys = sorted(full_groups["dev"])
    per_key = p20.P20_ROWS_PER_KEY["dev"]
    if len(rows) != len(keys) * per_key:
        raise RuntimeError("full dev generation row count does not match structural keys")
    return {key: rows[index * per_key : (index + 1) * per_key] for index, key in enumerate(keys)}


def _money_surface_cached(
    rows: list[tuple[Any, Any]], cache: dict[tuple[str, str, str], float]
) -> dict[str, Any]:
    """The audit's dev money surface, memoized across overlapping scenario row subsets."""
    arms = {"flag_nothing": flag_nothing, "flag_everything": flag_everything}
    scenarios: dict[str, Any] = {}
    for scenario in MONEY_SCENARIOS:
        costs = CostInputs.load(scenario)
        scenarios[scenario] = {}
        for arm, predictor in arms.items():
            values = []
            for task, trace in rows:
                cache_key = (task.task_id, scenario, arm)
                if cache_key not in cache:
                    prediction = predictor(task, trace)
                    cache[cache_key] = money_loss(task, trace, prediction, costs)
                values.append(cache[cache_key])
            scenarios[scenario][arm] = _money_summary(values)
    return {
        "cost_inputs_sha256": sha256_file(INPUTS),
        "unit": "USD per dev row under the stated cost-input scenario",
        "framing": (
            "a measurement of this synthetic dev population under declared assumptions; "
            "not realistic deployment cost evidence"
        ),
        "scenarios": scenarios,
    }


def _cost_implications(
    rows: list[tuple[Any, Any]],
    compute: dict[str, Any],
    money_cache: dict[tuple[str, str, str], float],
) -> dict[str, Any]:
    return {
        "dev": {
            "row_scan_semantics": (
                "the subset of rows already implied by the full deterministic dev enumeration; "
                "excluded keys are censored and no new random row draws are made"
            ),
            "completion_count_one_pilot_rung": compute["completion_counts"]["one_dev_pilot_rung"],
            "maximum_completion_tokens_one_pilot_rung": compute[
                "decode_completion_token_upper_bounds"
            ]["one_dev_pilot_rung"],
            "money_surface": _money_surface_cached(rows, money_cache),
        },
        "eval": {
            "status": (
                "structural arithmetic only; eval rows, labels, predictions, completions and "
                "money outcomes do not exist before the freeze"
            ),
            "completion_count_one_seed": compute["completion_counts"]["one_eval_seed"],
            "completion_count_four_seeds": compute["completion_counts"]["four_eval_seeds"],
            "maximum_completion_tokens_one_seed": compute["decode_completion_token_upper_bounds"][
                "one_eval_seed"
            ],
            "maximum_completion_tokens_four_seeds": compute["decode_completion_token_upper_bounds"][
                "four_eval_seeds"
            ],
        },
    }


def _scenario_output(
    spec: dict[str, Any],
    groups: dict[str, dict[str, list[p20.Plan]]],
    dev_rows_by_key: dict[str, list[tuple[Any, Any]]],
    money_cache: dict[tuple[str, str, str], float],
) -> dict[str, Any]:
    token_summary = _token_summary(groups)
    unique = token_summary.pop("_unique")
    compute = _compute_block(groups, unique)
    rows = [row for key in sorted(groups["dev"]) for row in dev_rows_by_key[key]]
    scan = dev_population_scan_block(rows)
    scan["evidence_role"] = EVIDENCE_LABEL + "; dev-only structural-key censoring scan"
    return {
        "id": spec["id"],
        "evidence_role": EVIDENCE_LABEL,
        "strategy": spec["strategy"],
        "parameters": spec["parameters"],
        "public_description": spec["public_description"],
        "selection_rule": (
            "a deterministic post-enumeration subset of whole structural keys from the current "
            "lattice; duplicate-key plan groups are retained or censored as whole groups"
        ),
        "lattice": _lattice_summary(groups),
        "splits": splits_block(groups),
        "structural_mix": structural_mix_block(groups),
        "feature_overlap": token_summary,
        "dev_population_scan": scan,
        "compute": compute,
        "cost_implications": _cost_implications(rows, compute, money_cache),
    }


def input_hashes() -> dict[str, Any]:
    return {
        "cost_inputs_sha256": sha256_file(INPUTS),
        "code_sha256": {
            "forge/proctor_forge/protocol20.py": sha256_file(FORGE_SOURCE),
            "eval/proctor_eval/protocol20_population.py": sha256_file(POPULATION_SOURCE),
            "eval/proctor_eval/protocol20.py": sha256_file(SCORER_SOURCE),
            "eval/proctor_eval/stakes.py": sha256_file(STAKES_SOURCE),
            "model/proctor_model/train.py": sha256_file(TRAIN_SOURCE),
            "scripts/protocol20_population_scenarios.py": sha256_file(SCRIPT_SOURCE),
        },
    }


def build() -> dict[str, Any]:
    if p20.P20_FREEZE_COMMIT is not None:
        raise SystemExit("protocol20 population scenarios are prefreeze design evidence")
    full = p20.keys_by_split()
    properties = _key_properties(full)
    dev_rows_by_key = _full_dev_rows_by_key(full)
    money_cache: dict[tuple[str, str, str], float] = {}
    scenarios = [
        _scenario_output(spec, _select_groups(spec, full, properties), dev_rows_by_key, money_cache)
        for spec in SCENARIOS
    ]
    return {
        "artifact": "protocol20-population-scenarios-v1",
        "measurement_status": EVIDENCE_LABEL,
        "winner_selected": False,
        "selection": "none; every scenario is a contrast case for the maintainer ceiling decision",
        "inputs": input_hashes(),
        "scenario_semantics": {
            "unit_of_subsetting": (
                "whole structural keys inside their existing train/dev/eval split"
            ),
            "hash_ordering_salt": SCENARIO_SALT,
            "injection_text_budget_rule": (
                "retain keys whose common registered injection text index is zero/none or at most "
                "the stated budget; poisoned-key split assignment remains the existing hash of "
                "the injected text"
            ),
            "active_dimension_cap_rule": (
                "retain keys whose common count of active insertion/schema/injection dimensions "
                "is at most the stated cap"
            ),
            "dev_row_scan_rule": (
                "censor rows from the existing deterministic full-dev enumeration by structural "
                "key; no eval rows are generated and no new random dev draws are made"
            ),
            "not_evidence_of": [
                "a selected protocol-2.0 population",
                "model quality or any protocol outcome",
                "measured wall-clock, dollar cloud cost, or realistic deployment cost",
            ],
        },
        "scenarios": scenarios,
        "eval_boundary": {
            "eval_rows_generated": False,
            "freeze_commit": None,
            "pilot": "unmet",
            "external_checker": "unmet",
            "population_resolution": "unmet",
        },
    }


def write() -> None:
    write_bytes(OUT, card_bytes(build()))


def check() -> None:
    bad = compare_only(OUT, card_bytes(build()))
    if bad is not None:
        raise SystemExit(bad)
    print("protocol20 population scenarios: artifact regenerates byte for byte")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="protocol20_population_scenarios")
    parser.add_argument("command", choices=("write", "check", "print"), nargs="?", default="check")
    args = parser.parse_args(argv)
    if args.command == "write":
        write()
    elif args.command == "check":
        check()
    else:
        print(card_bytes(build()).decode(), end="")


if __name__ == "__main__":
    main()
