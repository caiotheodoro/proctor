"""The post hoc external robustness artifact is deterministic and stays inside evidence."""

import json
import math
from fractions import Fraction
from pathlib import Path

import pytest
from proctor_eval import external_robustness as robust

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def artifact() -> dict:
    return json.loads((ROOT / "EXTERNAL_ROBUSTNESS.json").read_text())


def test_exact_sign_fraction_is_not_legacy_rounded_zero() -> None:
    exact = robust.exact_sign_fraction(40, 3)
    assert exact == Fraction(1661, 549755813888)
    assert float(exact) == pytest.approx(3.0213413992896676e-09)
    assert exact > 0
    assert robust.exact_sign_fraction(0, 0) == 1


def test_artifact_regenerates_byte_for_byte() -> None:
    assert robust.render(robust.build()) == (ROOT / "EXTERNAL_ROBUSTNESS.json").read_bytes()


def test_artifact_boundary_and_inputs(artifact: dict) -> None:
    assert artifact["generation"] == {
        "deterministic": True,
        "external_asset_execution": False,
        "human_labels_created": False,
        "inference_calls": 0,
        "usd_cost": 0,
    }
    assert "no frozen card" in artifact["status"]
    assert "post hoc" in artifact["status"]
    assert artifact["label_noise_analysis"]["partial_identification_not_correction"] is True
    assert "not proof of independence" in artifact["methods"]["effective_clusters"]
    assert "not noise estimates" in artifact["methods"]["noise_caps"]
    assert "not independent human truth" in artifact["label_noise_analysis"]["reason"]
    for name, digest in artifact["inputs"]["cards"].items():
        assert digest == robust.sha256_file(ROOT / name)


def test_all_frozen_cost_comparisons_have_collapse_and_noise_blocks(artifact: dict) -> None:
    entries = artifact["cost_comparison_sensitivity"]
    assert len(entries) == 38
    assert {"1.3", "1.4", "1.5"} == {key.split("/")[0] for key in entries}
    for entry in entries.values():
        assert entry["registered_unit_recomputed"]["matches_legacy_diff_within_1e-6"] is True
        assert set(entry["collapse_first_sensitivity"]) == {
            "registered_unit",
            "exact_text",
            "scenario_exact_text",
            "scenario",
            "generator",
        }
        noise = entry["checker_label_noise"]
        assert "independent human truth" in noise["non_identifiability"]
        assert "bounds only" in noise["non_identifiability"]
        assert noise["assumptions"]["gold_state_space"] == list(robust.GOLD_LABELS)
        assert "no estimated misclassification rate" in noise["assumptions"]["noise_process"]
        assert noise["assumptions"]["sensitivity"].startswith("not estimated")
        assert noise["assumptions"]["specificity"].startswith("not estimated")
        assert entry["conclusion"]["conclusion"] in {"robust", "fragile", "uninformative"}


def test_effective_cluster_counts_and_design_effects_are_machine_readable(artifact: dict) -> None:
    entry = artifact["cost_comparison_sensitivity"]["1.3/h11_ext_qwen7b_q4_audit"]
    exact_text = entry["collapse_first_sensitivity"]["exact_text"]
    assert exact_text["effective_independent_clusters_upper_bound"] == 92
    assert exact_text["rows"] == 200
    assert exact_text["unequal_cluster_size_design_effect"] == pytest.approx(2.32)
    scenario = entry["collapse_first_sensitivity"]["scenario"]
    assert scenario["effective_independent_clusters_upper_bound"] < 30
    assert (
        scenario["effective_cluster_status"] == "uninformative_too_few_nonempty_collapsed_clusters"
    )


def test_sign_test_corrections_cover_model_and_cheap_pair_controls(artifact: dict) -> None:
    corrections = artifact["sign_test_corrections"]
    assert len(corrections) == 11
    qwen = next(row for row in corrections if row["test"] == "h12_ext_qwen7b_q4")
    assert qwen["legacy_p"] == 0.0
    assert qwen["exact_p_fraction"] == [1661, 549755813888]
    assert qwen["exact_p_unrounded"] > 0
    assert qwen["support_direction_unchanged"] is True
    assert qwen["recomputed_counts_match_legacy"] is True
    cheap = [row for row in corrections if row["test"].startswith("cheap_pair_controls/")]
    assert len(cheap) == 5
    assert all(row["exact_p_fraction"][0] >= 0 for row in cheap)
    assert all(row["recomputed_counts_match_legacy"] for row in corrections)


def test_generator_matched_pair_subsets_are_explicit(artifact: dict) -> None:
    pairs = artifact["pair_control_sensitivity"]
    assert (
        pairs["1.3"]["model_pair_controls"]["ext_qwen7b_q4"]["generator_stratified"][
            "same_generator"
        ]["pairs"]
        == 0
    )
    h16 = pairs["1.5"]["model_pair_controls"]["ext15_qwen14b_q4_p13"]
    assert h16["generator_stratified"]["same_generator"]["pairs"] == 0
    assert h16["robustness_conclusion"]["conclusion"] == "fragile"
    all_pairs = pairs["1.5"]["model_pair_controls_all_matched_pairs_descriptive"][
        "ext15_qwen14b_q4_p13"
    ]
    assert all_pairs["generator_stratified"]["same_generator"]["pairs"] == 41
    assert all_pairs["robustness_conclusion"]["conclusion"] in {"robust", "fragile"}


def test_pair_noise_breaking_points_are_deterministic_bounds(artifact: dict) -> None:
    control = artifact["pair_control_sensitivity"]["1.5"]["cheap_controls"]["rules_literal"]
    noise = control["overall"]["noise_partial_identification"]
    assert noise["breaking_point"]["pair_outcome_reclassifications"] == 28
    assert noise["cap_intervals"]
    for interval in noise["cap_intervals"]:
        assert -1 <= interval["lower_discordant_difference"] <= 1
        assert -1 <= interval["upper_discordant_difference"] <= 1
    assert "not corrections" in noise["non_identifiability"]


def test_conclusion_vocabulary_and_counts(artifact: dict) -> None:
    counts = artifact["conclusions"]["cost_comparison_conclusions"]
    assert set(counts) == {"robust", "fragile", "uninformative"}
    assert sum(counts.values()) == len(artifact["cost_comparison_sensitivity"])
    assert counts["uninformative"] > 0
    assert math.isfinite(sum(float(value) for value in counts.values()))
