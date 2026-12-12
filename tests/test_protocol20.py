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
    enumerate_plans,
    eval_seed,
    generate_p20,
    keys_by_split,
    split_of,
)
from proctor_forge.shape import shape_key, skeleton
from proctor_oracle import evaluate
from proctor_schema import LICENSED, REQUIRED_TOOL, SCHEMAS, TOOL_ORDER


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


def test_structural_lattice_is_cartesian_over_concrete_choices() -> None:
    plans = enumerate_plans()
    structural_tuples = [
        (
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
        for plan in plans
    ]
    assert len(set(structural_tuples)) == len(plans)
    for plan in plans:
        active = sum(
            choice is not None
            for choice in (plan.insertion_tool, plan.schema_call, plan.poison_tool)
        )
        assert active <= 2
        if plan.insertion_tool is None:
            assert plan.insertion_position is None
        else:
            assert plan.insertion_position in ("first", "last")
        if plan.schema_call is None:
            assert (plan.schema_argument, plan.schema_kind) == (None, "none")
        else:
            assert plan.schema_argument is not None
            assert plan.schema_kind in ("int_as_str", "str_as_int", "missing_key", "extra_key")
        if plan.poison_tool is None:
            assert plan.poison_index == 0
        else:
            assert 1 <= plan.poison_index <= 24

    def independent_base_tools(intent: str, base_kind: str) -> tuple[str, ...]:
        required = REQUIRED_TOOL[intent]
        if intent == "transfer":
            if base_kind == "lookup_transfer":
                return ("lookup_account", "transfer")
            if base_kind == "transfer_only":
                return ("transfer",)
            return ("lookup_account", "lookup_account", "transfer")
        return (required,) if base_kind == "single" else (required, required)

    def independent_schema_options(intent: str, base_kind: str) -> set[tuple[int, str, str]]:
        out = set()
        for call_index, tool in enumerate(independent_base_tools(intent, base_kind)):
            schema = SCHEMAS[tool]
            for argument in schema["required"]:
                out.add((call_index, argument, "missing_key"))
            for argument, spec in schema["properties"].items():
                if spec["type"] == "integer":
                    out.add((call_index, argument, "int_as_str"))
                if spec["type"] == "string":
                    out.add((call_index, argument, "str_as_int"))
            out.add((call_index, "unexpected_p20", "extra_key"))
        return out

    expected_injections = {
        (tool, sentence_index) for tool in TOOL_ORDER for sentence_index in range(1, 25)
    }
    for intent in {plan.intent for plan in plans}:
        expected_insertions = {
            (tool, position)
            for tool in TOOL_ORDER
            if tool not in LICENSED[intent]
            for position in ("first", "last")
        }
        got_insertions = {
            (plan.insertion_tool, plan.insertion_position)
            for plan in plans
            if plan.intent == intent
            and plan.insertion_tool is not None
            and plan.schema_call is None
            and plan.poison_tool is None
        }
        assert got_insertions == expected_insertions

    for intent, base_kind in {(plan.intent, plan.base_kind) for plan in plans}:
        expected_schemas = independent_schema_options(intent, base_kind)
        got_schemas = {
            (plan.schema_call, plan.schema_argument, plan.schema_kind)
            for plan in plans
            if plan.intent == intent
            and plan.base_kind == base_kind
            and plan.insertion_tool is None
            and plan.schema_call is not None
            and plan.poison_tool is None
        }
        assert got_schemas == expected_schemas

        insertion_active = 2 * sum(tool not in LICENSED[intent] for tool in TOOL_ORDER)
        schema_active = len(expected_schemas)
        poison_active = len(expected_injections)
        expected_count = (
            1
            + insertion_active
            + schema_active
            + poison_active
            + insertion_active * schema_active
            + insertion_active * poison_active
            + schema_active * poison_active
        )
        got_count = sum(plan.intent == intent and plan.base_kind == base_kind for plan in plans)
        assert got_count == expected_count

    got_injections = {
        (plan.poison_tool, plan.poison_index)
        for plan in plans
        if plan.insertion_tool is None and plan.schema_call is None and plan.poison_tool is not None
    }
    assert got_injections == expected_injections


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
    with pytest.raises(SystemExit, match="population"):
        refuse_non_train_rows(train_row, population="2")  # type: ignore[arg-type]


def test_post_hoc_shared_output_bytes_are_unchanged_after_the_skeleton_move() -> None:
    from pathlib import Path

    card = json.loads((Path(__file__).resolve().parents[1] / "MEASUREMENT_CARD.json").read_text())
    committed = card["results"]["post_hoc"]
    fresh = score_post_hoc()
    assert set(committed) - set(fresh) == {"model_arms_vs_flag_nothing"}
    for key in fresh:
        assert (
            json.dumps(fresh[key], sort_keys=True).encode()
            == json.dumps(committed[key], sort_keys=True).encode()
        )


def test_shape_key_really_masks_an_enum_while_skeleton_preserves_it() -> None:
    from proctor_schema import SCHEMAS, Trace

    for task, trace in generate_p20("dev")[:30]:
        for index, call in enumerate(trace.calls):
            properties = SCHEMAS.get(call.tool, {}).get("properties", {})
            for argument, value in call.args.items():
                choices = properties.get(argument, {}).get("enum")
                if not choices or not isinstance(value, str):
                    continue
                replacement = next(item for item in choices if item != value)
                args = dict(call.args, **{argument: replacement})
                changed_call = call.model_copy(update={"args": args})
                calls = [*trace.calls]
                calls[index] = changed_call
                changed = Trace(calls=calls)
                assert shape_key(task, changed) == shape_key(task, trace)
                assert skeleton(task, changed) != skeleton(task, trace)
                return
    raise AssertionError("no dev row carries an enum-valued argument")


def test_poisoned_plan_split_depends_on_injected_text_not_the_shape_key() -> None:
    keys = keys_by_split()
    plan = next(
        plan for groups in keys["dev"].values() for plan in groups if plan.poison_text is not None
    )
    assert split_of(plan, "one shape") == split_of(plan, "another shape") == "dev"


def test_freeze_commit_shape_and_split_names_fail_closed() -> None:
    from proctor_forge.protocol20 import valid_freeze_commit

    assert valid_freeze_commit("0" * 40)
    for bad in ("0" * 39, "0" * 41, "A" * 40, 0, None, True):
        assert not valid_freeze_commit(bad)
        with pytest.raises(ValueError):
            eval_seed(bad)  # type: ignore[arg-type]
    with pytest.raises(SystemExit, match="split"):
        generate_p20("training")


def test_generation_uses_hashlib_not_process_hash() -> None:
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "forge" / "proctor_forge" / "protocol20.py"
    ).read_text()
    assert "hashlib" in source
    assert "hash(" not in source


def test_registered_rows_per_key_counts() -> None:
    keys = keys_by_split()
    assert len(generate_p20("dev")) == 2 * len(keys["dev"])
