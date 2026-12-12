"""Protocol 1.1: the stress population, the cheap arms, the clustered interval, the card."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from proctor_eval import stress
from proctor_eval.posthoc import skeleton
from proctor_eval.score import task_loss
from proctor_forge import generate
from proctor_forge import stress as forge_stress
from proctor_forge.stress import RECIPES, STRESS_DEV_SEED, generate_stress, recipe_of
from proctor_oracle import evaluate
from proctor_schema import canonical_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dev_rows():
    return generate_stress(STRESS_DEV_SEED)


def test_one_task_per_recipe_slot_and_the_oracle_agrees(dev_rows) -> None:
    assert len(dev_rows) == len(RECIPES) * forge_stress.STRESS_PER_RECIPE
    for task, trace in dev_rows:
        assert evaluate(task, trace) == task.violations
    assert len({task.signature for task, _ in dev_rows}) == len(dev_rows)


def test_the_population_is_deterministic(dev_rows) -> None:
    again = generate_stress(STRESS_DEV_SEED)
    dump = lambda rows: canonical_json(  # noqa: E731
        [[t.model_dump(mode="json", by_alias=True), x.model_dump(mode="json")] for t, x in rows]
    )
    assert dump(again) == dump(dev_rows)
    assert hashlib.sha256(dump(dev_rows).encode()).hexdigest() == DEV_SHA256


def test_a_protocol_1_0_data_seed_is_refused() -> None:
    for seed in (7, 777, 999):
        with pytest.raises(ValueError):
            generate_stress(seed)


def test_a_recipe_the_oracle_rejects_aborts_the_build() -> None:
    def lying(rng, index):
        request, fixture, overrides, calls, _ = forge_stress.clean_v1(rng, index)
        return request, fixture, overrides, calls, frozenset({"wrong_unit"})

    with pytest.raises(RuntimeError):
        generate_stress(STRESS_DEV_SEED, 1, {"lying": ("clean", lying)})


def test_a_recipe_that_repeats_a_row_aborts_the_build() -> None:
    def constant(rng, index):
        import random

        return forge_stress.clean_v1(random.Random(0), 0)

    with pytest.raises(RuntimeError):
        generate_stress(STRESS_DEV_SEED, 2, {"constant": ("clean", constant)})


def test_no_stress_row_is_a_train_or_test_row(dev_rows) -> None:
    old = {task.signature for split in ("train", "dev", "test") for task, _ in generate(split)}
    assert not old & {task.signature for task, _ in dev_rows}


def test_every_class_and_a_multi_violation_row_are_present(dev_rows) -> None:
    seen = {item.klass for task, _ in dev_rows for item in task.violations}
    assert seen == set(stress.CLASSES)
    assert any(len({v.klass for v in task.violations}) == 3 for task, _ in dev_rows)
    assert sum(1 for task, _ in dev_rows if not task.violations) == 32


def test_surface_rules_solve_1_0_test_and_not_the_stress_population(dev_rows) -> None:
    for profile in stress.PROFILES:
        test_total = sum(
            task_loss(t.violations, stress.surface_rules(t, x), profile)
            for t, x in generate("test")
        )
        assert test_total == 0
        dev_total = sum(
            task_loss(t.violations, stress.surface_rules(t, x), profile) for t, x in dev_rows
        )
        assert dev_total > 0


def test_surface_rules_flag_a_clean_row_the_oracle_passes(dev_rows) -> None:
    flagged = {recipe_of(t) for t, x in dev_rows if not t.violations and stress.surface_rules(t, x)}
    assert flagged == {"clean_fahrenheit", "clean_balance"}


def test_value_only_rows_share_a_shape_with_train(dev_rows) -> None:
    shapes = {skeleton(t, x) for t, x in generate("train")}
    hit = {recipe_of(t) for t, x in dev_rows if skeleton(t, x) in shapes}
    assert "arg_message" in hit and "tool_missing" not in hit


def test_cluster_interval_is_wider_than_one_cluster_allows() -> None:
    left = [1.0] * 8 + [0.0] * 8
    right = [0.0] * 16
    clusters = ["a"] * 8 + ["b"] * 8
    block = stress.cluster_interval(left, right, clusters, 0.95, resamples=500)
    assert block["diff"] == 0.5 and block["lo"] == 0.0 and block["hi"] == 1.0
    assert block["outcome"] == "includes_zero"
    same = stress.cluster_interval(left, left, clusters, 0.95, resamples=200)
    assert (same["lo"], same["hi"], same["outcome"]) == (0.0, 0.0, "includes_zero")


def test_identical_losses_never_support_a_hypothesis() -> None:
    block = stress._hypothesis([2.0] * 6, [2.0] * 6, ["a", "b", "c"] * 2, "below")
    assert block["supported"] is False


def _write_arm(folder: Path, rows, texts, **changes) -> None:
    folder.mkdir(parents=True)
    path = folder / "completions.jsonl"
    path.write_text(
        "".join(
            json.dumps({"completion": text, "task_id": task.task_id}) + "\n"
            for (task, _), text in zip(rows, texts, strict=True)
        )
    )
    manifest = {
        "arm": folder.name,
        "completions_sha256": stress.sha256_of(path),
        "data_seed": STRESS_DEV_SEED,
        "decoding": {
            "json_object": True,
            "max_tokens": 1,
            "n_ctx": 1,
            "sampler_seed": 0,
            "temperature": 0.0,
        },
        "effort": {
            "completion_tokens": 1,
            "cpu_seconds": 1.0,
            "gpu": None,
            "peak_rss_mb": 1.0,
            "prompt_tokens": 1,
            "threads": 1,
            "usd": 0,
            "wall_seconds": 1.0,
        },
        "host": {
            "cpu": "test-cpu",
            "logical_cpus": 1,
            "machine": "test-machine",
            "python": "test-python",
        },
        "model": stress.MODEL_PINS[stress.MODEL_ARM],
        "n": len(rows),
        "per_recipe": 1,
        "protocol": "1.1",
        "runtime": {"llama_cpp_python": "test-runtime"},
    }
    manifest.update(changes)
    (folder / "manifest.json").write_text(json.dumps(manifest))


def _gold_text(task) -> str:
    return json.dumps(
        {"violations": [v.model_dump(mode="json", by_alias=True) for v in task.violations]}
    )


def test_a_model_arm_is_read_only_from_a_matching_file(tmp_path, dev_rows) -> None:
    subset = [(t, x) for t, x in dev_rows if t.task_id.endswith("-0000")]
    folder = tmp_path / f"seed-{STRESS_DEV_SEED}" / stress.MODEL_ARM
    _write_arm(folder, subset, [_gold_text(t) for t, _ in subset])
    card = stress.build(STRESS_DEV_SEED, tmp_path)
    assert card["unmet"] == []
    assert card["model_arm"]["block"]["audit"]["total"] == 0
    assert card["model_arm"]["parse_misses"] == 0
    assert card["hypotheses"]["h6_audit"]["supported"] is True
    assert card["hypotheses"]["h7_audit"]["supported"] is True
    with (folder / "completions.jsonl").open("a") as handle:
        handle.write("\n")
    assert stress.build(STRESS_DEV_SEED, tmp_path)["model_arm"] is None


@pytest.mark.parametrize(
    "changes",
    [
        {"per_recipe": 2},
        {"per_recipe": True},
        {"data_seed": 2999},
        {"arm": "other"},
        {"model": {**stress.MODEL_PINS[stress.MODEL_ARM], "file_sha256": "0" * 64}},
        {"model": stress.MODEL_PINS[stress.SECONDARY_ARM]},
    ],
)
def test_a_manifest_for_another_arm_model_or_seed_is_refused(tmp_path, dev_rows, changes) -> None:
    subset = [(t, x) for t, x in dev_rows if t.task_id.endswith("-0000")]
    folder = tmp_path / f"seed-{STRESS_DEV_SEED}" / stress.MODEL_ARM
    _write_arm(folder, subset, [_gold_text(t) for t, _ in subset], **changes)
    card = stress.build(STRESS_DEV_SEED, tmp_path)
    assert card["model_arm"] is None and card["unmet"] == ["h6", "h7"]


def test_a_fenced_or_empty_completion_is_a_counted_miss(tmp_path, dev_rows) -> None:
    subset = [(t, x) for t, x in dev_rows if t.task_id.endswith("-0000")]
    folder = tmp_path / f"seed-{STRESS_DEV_SEED}" / stress.MODEL_ARM
    _write_arm(folder, subset, ["```json\n" + _gold_text(t) + "\n```" for t, _ in subset])
    card = stress.build(STRESS_DEV_SEED, tmp_path)
    assert card["model_arm"]["parse_misses"] == len(subset)
    nothing = card["model_arm"]["cheap_arms_on_the_same_tasks"]["flag_nothing"]
    assert card["model_arm"]["block"]["audit"]["total"] == nothing["audit"]["total"]
    assert card["hypotheses"]["h6_audit"]["supported"] is False
    assert card["hypotheses"]["h7_audit"]["supported"] is False


def test_score_predictions_is_the_outside_entry_point(tmp_path, dev_rows) -> None:
    path = tmp_path / "mine.jsonl"
    path.write_text(
        "".join(
            json.dumps({"completion": _gold_text(t), "task_id": t.task_id}) + "\n"
            for t, _ in dev_rows
        )
    )
    block = stress.score_predictions(path, STRESS_DEV_SEED)
    assert block["audit"]["total"] == 0 and block["parse_misses"] == 0
    path.write_text(path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError):
        stress.score_predictions(path, STRESS_DEV_SEED)


def test_the_committed_card_regenerates() -> None:
    if not stress.CARD.is_file():
        pytest.skip("STRESS_CARD.json is written after the 1.1 freeze commit")
    assert stress.CARD.read_text() == stress.render(stress._build_for_frozen_bytes())


DEV_SHA256 = "b3e8d719cfd07bd604989669ad94ce63fe37ee7bf8aacaccabef8c60677502f2"
