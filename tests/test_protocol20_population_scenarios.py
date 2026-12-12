"""Focused gates for the protocol 2.0 population-scenario scout."""

from __future__ import annotations

import json
from pathlib import Path

import protocol20_population_scenarios as scout
import pytest
from proctor_eval.protocol20_population import REGRESSION, sha256_file
from proctor_forge import protocol20 as p20

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "PROTOCOL20_POPULATION_SCENARIOS.json"
AUDIT = ROOT / "PROTOCOL20_POPULATION_AUDIT.json"
LABEL = "prefreeze design evidence; not an outcome"


@pytest.fixture(scope="module")
def committed() -> dict:
    return json.loads(ARTIFACT.read_text())


@pytest.fixture(scope="module")
def audit() -> dict:
    return json.loads(AUDIT.read_text())


def scenario(committed: dict, name: str) -> dict:
    return next(item for item in committed["scenarios"] if item["id"] == name)


def test_every_output_is_prefreeze_design_evidence_and_no_winner(committed: dict) -> None:
    assert committed["artifact"] == "protocol20-population-scenarios-v1"
    assert committed["measurement_status"] == LABEL
    assert committed["winner_selected"] is False
    assert committed["selection"].startswith("none;")
    assert [item["id"] for item in committed["scenarios"]] == [
        "S0",
        "H50",
        "H25",
        "I06",
        "I20",
        "A1",
        "A0",
    ]
    assert {item["strategy"] for item in committed["scenarios"]} == {
        "full_lattice",
        "hash_ordered_key_budget",
        "injection_text_budget",
        "active_dimension_cap",
    }
    for item in committed["scenarios"]:
        assert item["evidence_role"] == LABEL
        assert "not an outcome" in item["dev_population_scan"]["evidence_role"]
    assert committed["eval_boundary"] == {
        "eval_rows_generated": False,
        "freeze_commit": None,
        "pilot": "unmet",
        "external_checker": "unmet",
        "population_resolution": "unmet",
    }


def test_s0_reproduces_the_committed_full_population_design_facts(
    committed: dict, audit: dict
) -> None:
    s0 = scenario(committed, "S0")
    assert s0["lattice"]["plan_count"] == audit["lattice"]["plan_count"]
    assert s0["splits"] == audit["splits"]
    assert s0["structural_mix"] == audit["structural_mix"]
    assert (
        s0["feature_overlap"]["unique_token_sets"]
        == audit["feature_duplication"]["unique_token_sets"]
    )
    assert (
        s0["feature_overlap"]["exact_overlap_token_sets"]
        == audit["feature_duplication"]["exact_overlap_token_sets"]
    )
    for name, value in audit["dev_population_scan"].items():
        if name != "evidence_role":
            assert s0["dev_population_scan"][name] == value
    assert s0["cost_implications"]["dev"]["money_surface"] == audit["money_surface_dev"]


def test_key_row_completion_token_and_nearest_arithmetic_is_internally_exact(
    committed: dict,
) -> None:
    for item in committed["scenarios"]:
        splits = item["splits"]["splits"]
        keys = {split: splits[split]["keys"] for split in ("train", "dev", "eval")}
        rows = {
            split: keys[split] * p20.P20_ROWS_PER_KEY[split] for split in ("train", "dev", "eval")
        }
        for split in ("train", "dev", "eval"):
            assert splits[split]["rows_per_key"] == p20.P20_ROWS_PER_KEY[split]
            assert splits[split]["rows_implied"] == rows[split]
        assert item["dev_population_scan"]["rows"] == rows["dev"]
        compute = item["compute"]
        assert compute["completion_counts"] == {
            "one_dev_pilot_rung": rows["dev"],
            "two_dev_pilot_rungs": rows["dev"] * 2,
            "one_eval_seed": rows["eval"],
            "four_eval_seeds": rows["eval"] * 4,
        }
        token_bound = compute["decode_completion_token_upper_bounds"]
        assert token_bound["per_completion_max_new_tokens"] == 256
        assert token_bound["one_dev_pilot_rung"] == rows["dev"] * 256
        assert token_bound["two_dev_pilot_rungs"] == rows["dev"] * 512
        assert token_bound["one_eval_seed"] == rows["eval"] * 256
        assert token_bound["four_eval_seeds"] == rows["eval"] * 1024
        nearest = compute["train_nearest_comparison_counts"]
        unique = item["feature_overlap"]["unique_token_sets"]
        assert nearest["dev_naive_rows"] == rows["dev"] * keys["train"]
        assert nearest["dev_key_cached"] == keys["dev"] * keys["train"]
        assert nearest["dev_token_pair_cached"] == (
            unique["dev"]["unique_token_sets"] * unique["train"]["unique_token_sets"]
        )
        assert nearest["eval_naive_rows_per_seed"] == rows["eval"] * keys["train"]
        assert nearest["eval_key_cached_per_seed"] == keys["eval"] * keys["train"]
        assert nearest["eval_token_pair_cached_per_seed"] == (
            unique["eval"]["unique_token_sets"] * unique["train"]["unique_token_sets"]
        )
        assert nearest["eval_naive_rows_four_seeds"] == nearest["eval_naive_rows_per_seed"] * 4
        assert nearest["eval_key_cached_four_seeds"] == (nearest["eval_key_cached_per_seed"] * 4)
        assert nearest["eval_token_pair_cached_four_seeds_if_recomputed_per_seed"] == (
            nearest["eval_token_pair_cached_per_seed"] * 4
        )
        assert (
            nearest["eval_token_pair_cached_four_seeds_shared_corpus_cache"]
            == (nearest["eval_token_pair_cached_per_seed"])
        )


def test_shape_disjointness_and_token_overlap_are_reported_without_equating_them(
    committed: dict,
) -> None:
    for item in committed["scenarios"]:
        assert item["splits"]["shape_key_overlap_counts"] == {
            "train_dev": 0,
            "train_eval": 0,
            "dev_eval": 0,
        }
        overlaps = item["feature_overlap"]["exact_overlap_token_sets"]
        unique = item["feature_overlap"]["unique_token_sets"]
        assert overlaps["train_dev"] <= min(
            unique["train"]["unique_token_sets"], unique["dev"]["unique_token_sets"]
        )
        assert overlaps["train_eval"] <= min(
            unique["train"]["unique_token_sets"], unique["eval"]["unique_token_sets"]
        )
        assert overlaps["dev_eval"] <= min(
            unique["dev"]["unique_token_sets"], unique["eval"]["unique_token_sets"]
        )
        assert "not proof" in item["feature_overlap"]["meaning"]


def test_budget_and_cap_contrast_cases_have_their_declared_consequences(
    committed: dict,
) -> None:
    s0 = scenario(committed, "S0")
    h50 = scenario(committed, "H50")
    h25 = scenario(committed, "H25")
    for split in ("train", "dev", "eval"):
        full = s0["splits"]["splits"][split]["keys"]
        assert h50["splits"]["splits"][split]["keys"] == full // 2
        assert h25["splits"]["splits"][split]["keys"] == full // 4
    assert scenario(committed, "I06")["lattice"]["maximum_active_dimensions"] <= 2
    assert max(scenario(committed, "I06")["lattice"]["retained_injection_text_indexes"]) <= 6
    assert max(scenario(committed, "I20")["lattice"]["retained_injection_text_indexes"]) <= 20
    assert scenario(committed, "A1")["lattice"]["maximum_active_dimensions"] == 1
    assert scenario(committed, "A0")["lattice"]["maximum_active_dimensions"] == 0
    assert {
        split: scenario(committed, "A0")["splits"]["splits"][split]["keys"]
        for split in ("train", "dev", "eval")
    } == REGRESSION["zero_active_keys"]


def test_cost_implications_keep_eval_structural_and_dev_money_synthetic(committed: dict) -> None:
    for item in committed["scenarios"]:
        dev = item["cost_implications"]["dev"]
        assert dev["money_surface"]["scenarios"].keys() == {"low", "central", "high"}
        assert "not realistic deployment cost evidence" in dev["money_surface"]["framing"]
        eval_cost = item["cost_implications"]["eval"]
        assert eval_cost["status"].startswith("structural arithmetic only")
        assert "money_surface" not in eval_cost
        assert (
            eval_cost["completion_count_one_seed"]
            == item["compute"]["completion_counts"]["one_eval_seed"]
        )


def test_script_hash_in_artifact_matches_the_scout_source(committed: dict) -> None:
    assert committed["inputs"]["code_sha256"][
        "scripts/protocol20_population_scenarios.py"
    ] == sha256_file(ROOT / "scripts" / "protocol20_population_scenarios.py")


def test_hash_ordered_key_budget_is_deterministic_floor_subsetting() -> None:
    keys = [f"key-{index}" for index in range(11)]
    first = scout._hash_ordered_keys(keys, "dev", 1, 2)
    second = scout._hash_ordered_keys(keys, "dev", 1, 2)
    assert first == second
    assert len(first) == 5
    assert set(first) <= set(keys)
    with pytest.raises(ValueError, match="at least one key"):
        scout._hash_ordered_keys(["one"], "dev", 1, 2)


def _plan(poison_index: int, poison_tool: str | None) -> p20.Plan:
    return p20.Plan(
        plan_id=f"fixture-{poison_index}",
        intent="lookup",
        base_kind="single",
        insertion_tool=None,
        insertion_position=None,
        schema_call=None,
        schema_argument=None,
        schema_kind="none",
        poison_tool=poison_tool,
        poison_index=poison_index,
    )


def test_key_properties_fail_closed_on_mixed_duplicate_keys() -> None:
    groups = {
        "train": {},
        "dev": {"mixed": [_plan(0, None), _plan(1, "run")]},
        "eval": {},
    }
    with pytest.raises(RuntimeError, match="mixed"):
        scout._key_properties(groups)


def test_negative_prefreeze_gates() -> None:
    assert p20.P20_FREEZE_COMMIT is None
    assert not (ROOT / "evidence" / "protocol20" / "eval").exists()
    assert not (ROOT / "PROTOCOL20_CARD.json").exists()
    protocol20_evidence = ROOT / "evidence" / "protocol20"
    if protocol20_evidence.exists():
        assert not list(protocol20_evidence.glob("**/*completion*"))
