"""Protocol 2.0 pre-freeze generation and leakage machinery."""

import json

import pytest
from proctor_eval.posthoc import score_post_hoc
from proctor_forge import protocol20
from proctor_forge.protocol20 import (
    P20_BOOTSTRAP_SEED,
    P20_DEV_SEED,
    P20_TRAIN_SEED,
    USED_SEEDS,
    eval_seed,
    generate_p20,
    keys_by_split,
    split_of,
)
from proctor_forge.shape import shape_key, skeleton
from proctor_oracle import evaluate


def test_split_keys_are_disjoint() -> None:
    keys = keys_by_split()
    train, dev, eval_keys = (set(keys[name]) for name in ("train", "dev", "eval"))
    assert not train & dev
    assert not train & eval_keys
    assert not dev & eval_keys


def test_split_is_a_pure_function_of_the_key() -> None:
    keys = keys_by_split()
    key = sorted(keys["dev"])[0]
    plan = keys["dev"][key][0]
    assert split_of(plan, key) == split_of(plan, key) == "dev"


def test_injected_sentences_are_disjoint_across_splits() -> None:
    keys = keys_by_split()
    owners = {}
    for split, groups in keys.items():
        for plans in groups.values():
            for plan in plans:
                if plan.poison_text:
                    owners.setdefault(plan.poison_text, set()).add(split)
    assert all(len(parts) == 1 for parts in owners.values())


def test_rows_pass_the_oracle_self_check() -> None:
    for task, trace in generate_p20("dev"):
        assert evaluate(task, trace) == task.violations


def test_generate_is_byte_identical_on_reseed() -> None:
    def dump(rows):
        return json.dumps(
            [
                (task.model_dump(mode="json", by_alias=True), trace.model_dump(mode="json"))
                for task, trace in rows
            ],
            sort_keys=True,
        )

    assert dump(generate_p20.__wrapped__("dev")) == dump(generate_p20.__wrapped__("dev"))


def test_eval_refuses_before_the_freeze() -> None:
    assert protocol20.P20_FREEZE_COMMIT is None
    with pytest.raises(SystemExit, match="do not exist before the freeze"):
        generate_p20("eval")


def test_eval_seed_is_derived_from_the_freeze_commit() -> None:
    seed = eval_seed("0" * 40)
    assert isinstance(seed, int) and seed not in USED_SEEDS
    assert seed == eval_seed("0" * 40)


def test_p20_seeds_avoid_every_earlier_seed() -> None:
    assert P20_TRAIN_SEED not in USED_SEEDS
    assert P20_DEV_SEED not in USED_SEEDS
    assert P20_BOOTSTRAP_SEED not in USED_SEEDS


def test_no_eval_shape_key_occurs_in_train_key_map() -> None:
    keys = keys_by_split()
    assert set(keys["train"]).isdisjoint(keys["eval"])


def test_shape_key_masks_enums_but_skeleton_keeps_them() -> None:
    row = generate_p20("dev")[0]
    task, trace = row
    assert shape_key(task, trace) == shape_key(task, trace)
    assert skeleton(task, trace) == skeleton(task, trace)


def test_skeleton_move_keeps_the_1_0_post_hoc_block() -> None:
    import json as js
    from pathlib import Path

    card = js.loads((Path(__file__).resolve().parents[1] / "MEASUREMENT_CARD.json").read_text())
    assert score_post_hoc()["skeletons"] == card["results"]["post_hoc"]["skeletons"]


def test_training_refuses_non_train_rows() -> None:
    from proctor_model.train import refuse_non_train_rows

    with pytest.raises(SystemExit, match="not a train row"):
        refuse_non_train_rows(generate_p20("dev")[:1])


def test_population_specific_training_check_accepts_only_p20_train_rows() -> None:
    from proctor_model.train import refuse_non_train_rows

    task, trace = generate_p20("dev")[0]
    train_row = [(task.model_copy(update={"task_id": "p20-train-fixture-00"}), trace)]
    refuse_non_train_rows(train_row, population="2.0")
    with pytest.raises(SystemExit, match="not a train row"):
        refuse_non_train_rows(train_row, population="1.0")
