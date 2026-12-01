"""Post hoc diagnostics: the empty prediction, the lookup arm, and what the interval measures."""

from fractions import Fraction

import pytest
from proctor_eval.posthoc import (
    FRESH_DATA_SEEDS,
    fit_train_lookup,
    fresh_seed_means,
    miss_and_false_alarm_weight,
    model_arms_vs_flag_nothing,
    score_post_hoc,
    skeleton,
    stratified_paired_diff,
)
from proctor_forge.generate import generate, generate_seeded
from proctor_schema import SPLITS


@pytest.fixture(scope="module")
def post() -> dict:
    return score_post_hoc()


def test_flag_nothing_beats_the_declared_floor_on_both_profiles(post) -> None:
    arms = post["arms"]
    assert arms["flag_nothing"]["enforce"]["total"] == 720
    assert arms["flag_nothing"]["audit"]["total"] == 3600
    for profile in ("audit", "enforce"):
        assert arms["flag_nothing"][profile]["total"] < arms["flag_everything"][profile]["total"]
        assert post["best_constant"][profile] == "flag_nothing"
        assert arms["oracle"][profile]["total"] == 0


def test_schema_only_gains_exactly_the_schema_break_cell_over_flag_nothing(post) -> None:
    per_cell = SPLITS["test"]["per_cell"]
    gain = post["schema_only_minus_flag_nothing"]
    assert gain["enforce"]["total"] == -1 * 1 * per_cell
    assert gain["audit"]["total"] == -1 * 5 * per_cell
    assert gain["enforce"]["max_within_cell_sd"] == 0
    assert gain["audit"]["max_within_cell_sd"] == 0


def test_crossover_is_outside_both_frozen_profiles(post) -> None:
    cross = post["constant_arm_crossover"]
    assert cross["flag_everything_missed_weight"] == 0
    assert Fraction(cross["flag_everything_false_alarm_weight"], 720) == Fraction(5925, 720)
    assert cross["fn_over_fp"] == round(5925 / 720, 6)
    assert all(ratio < cross["fn_over_fp"] for ratio in cross["frozen_fn_over_fp"].values())


def test_miss_and_false_alarm_split_inverts_the_two_profiles() -> None:
    missed, false_alarm = miss_and_false_alarm_weight(Fraction(5 * 7 + 3), Fraction(7 + 5 * 3))
    assert (missed, false_alarm) == (7, 3)


def test_the_lookup_arm_reads_no_gold_label_at_predict_time() -> None:
    rows = generate("test")
    by_cell = {task.task_id.split("-")[1]: (task, trace) for task, trace in rows}
    task, trace = by_cell["arg_mismatch"]
    blank = task.model_copy(update={"violations": [], "signature": ""})
    assert skeleton(blank, trace) == skeleton(task, trace)


def test_every_test_skeleton_is_in_train_and_the_lookup_arm_is_near_zero(post) -> None:
    assert post["skeletons"] == {"test": 12, "test_seen_in_train": 12, "train": 12}
    lookup = post["arms"]["train_lookup"]
    assert lookup["enforce"]["total"] == 175
    assert lookup["audit"]["total"] == 35
    cells = post["per_cell_losses"]["train_lookup"]["enforce"]
    assert {cell for cell, values in cells.items() if values != [0.0]} == {"clean"}
    assert lookup["enforce"]["total"] < post["arms"]["schema_only"]["enforce"]["total"]


def test_lookup_table_is_fit_on_train_only() -> None:
    table = fit_train_lookup(generate("train"))
    assert len(table) == 12
    assert sum(1 for label in table.values() if label == ()) == 6


def test_fresh_data_seeds_do_not_move_a_model_free_mean(post) -> None:
    fresh = post["fresh_data_seeds"]
    assert fresh["seeds"] == list(FRESH_DATA_SEEDS)
    assert len(fresh["seeds"]) >= 4
    assert fresh["max_across_seed_sd"] == 0
    for arm in ("flag_everything", "flag_nothing", "schema_only"):
        for profile in ("audit", "enforce"):
            assert fresh["means"][arm][profile] == [post["arms"][arm][profile]["mean"]]


def test_fresh_seeds_are_new_draws_and_never_a_frozen_seed() -> None:
    frozen = {task.signature for task, _ in generate("test")}
    drawn = {task.signature for task, _ in generate_seeded("fresh2001", 2001, 36)}
    assert len(drawn) == 252
    assert not frozen & drawn
    with pytest.raises(ValueError, match="frozen"):
        fresh_seed_means((999,))


def test_generate_is_generate_seeded_on_the_frozen_spec() -> None:
    spec = SPLITS["dev"]
    left = [(t.model_dump(), tr.model_dump()) for t, tr in generate("dev")]
    right = [
        (t.model_dump(), tr.model_dump())
        for t, tr in generate_seeded("dev", spec["seed"], spec["per_cell"])
    ]
    assert left == right


def test_stratified_interval_is_inside_the_pre_registered_one(post) -> None:
    strat = post["h1_stratified"]
    assert strat["cells_with_zero_sd"] == 6
    assert strat["within_cell_sd"]["clean"] > 0
    assert strat["lo"] < strat["diff"] < strat["hi"] < 0


def test_stratified_interval_has_no_width_when_cells_are_constant() -> None:
    left = [1.0] * 10 + [5.0] * 10
    right = [0.0] * 10 + [9.0] * 10
    out = stratified_paired_diff(left, right, ["a"] * 10 + ["b"] * 10, resamples=50)
    assert out["lo"] == out["hi"] == out["diff"] == -1.5


def test_model_arm_equivalence_reads_the_scored_blocks(post) -> None:
    nothing = post["arms"]["flag_nothing"]
    results = {
        "post_hoc": post,
        "judge": {
            "audit": {"mean": nothing["audit"]["mean"]},
            "enforce": {"mean": nothing["enforce"]["mean"]},
            "n": 252,
            "parse_misses": 250,
        },
        "h4": {"losses": [nothing["enforce"]["mean"], 1.0]},
    }
    assert model_arms_vs_flag_nothing(results) == {
        "judge_equals_flag_nothing": True,
        "judge_parsed_completions": 2,
        "trained_seeds": 2,
        "trained_seeds_equal_to_flag_nothing": 1,
    }
    assert model_arms_vs_flag_nothing({"post_hoc": post}) is None
