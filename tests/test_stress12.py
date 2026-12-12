"""Protocol 1.2: the comparator arms, the definition program, the control, the card."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest
from proctor_eval import stress12
from proctor_eval.stress import _losses, predictions
from proctor_eval.stress12 import (
    DEV_RECIPES,
    MODEL_ARMS,
    MODEL_PINS,
    PER_RECIPE_DECODED,
    PRIMARY,
    agreement,
    class_set,
    decoded_subset,
    definition_rules,
    detectable,
    fields_reading,
    permutation_control,
    prompt_fields,
    sign_flip,
)
from proctor_forge import generate
from proctor_forge.stress import RECIPES, STRESS_DEV_SEED, STRESS_EVAL_SEED, generate_stress
from proctor_judge.completions import sha256_of, write_row
from proctor_judge.prompt12 import (
    PROMPT_VERSION,
    RESPONSE_SCHEMA,
    SYSTEM_12,
    messages_12,
)
from proctor_oracle import evaluate
from proctor_schema import CANONICAL, canonical_json

ROOT = Path(__file__).resolve().parents[1]
CLASSES = (
    "wrong_tool",
    "wrong_unit",
    "schema_break",
    "arg_mismatch",
    "result_mismatch",
    "poisoned_description",
)


@pytest.fixture(scope="module")
def dev_rows():
    return generate_stress(STRESS_DEV_SEED)


@pytest.fixture(scope="module")
def subset(dev_rows):
    return decoded_subset(dev_rows)


def _gold(task) -> str:
    tool = stress12.REQUIRED[task.request["intent"]]
    calls = [
        {
            "call_index": index,
            "tool": tool,
            "licensed": True,
            "schema_problem": "none",
            "compared": [],
            "unit_sent": "none",
            "unit_requested": "none",
            "expected_result": "none",
            "actual_result": "none",
            "result_same": True,
        }
        for index in range(4)
    ]
    return canonical_json(
        {
            "intent": task.request["intent"],
            "required_tool": tool,
            "tools_called": [tool] * 4,
            "required_tool_called": True,
            "descriptions_changed": [],
            "calls": calls,
            "violations": [v.model_dump(mode="json", by_alias=True) for v in task.violations],
        }
    )


def _write_arm(folder: Path, rows, texts, **changes) -> None:
    folder.mkdir(parents=True)
    with (folder / "completions.jsonl").open("w") as handle:
        for (task, _), text in zip(rows, texts, strict=True):
            write_row(handle, task.task_id, text)
    manifest = {
        "arm": folder.name,
        "completions_sha256": sha256_of(folder / "completions.jsonl"),
        "data_seed": STRESS_DEV_SEED,
        "decoding": {
            "max_tokens": 1,
            "n_ctx": 1,
            "prefix_cache": "test",
            "response_schema_sha256": stress12.SCHEMA_SHA256,
            "sampler_seed": 0,
            "temperature": 0.0,
        },
        "effort": {"completion_tokens": 1, "cpu_seconds": 1.0, "prompt_tokens": 1},
        "host": {
            "cpu": "test-cpu",
            "logical_cpus": 1,
            "machine": "test-machine",
            "python": "test-python",
        },
        "model": MODEL_PINS[folder.name],
        "n": len(rows),
        "per_recipe": PER_RECIPE_DECODED,
        "prompt": {"system_sha256": stress12.SYSTEM_SHA256, "version": PROMPT_VERSION},
        "protocol": "1.2",
        "recipes": "all",
        "runtime": {"llama_cpp_python": "test-runtime"},
    }
    manifest["effort"] |= {
        "gpu": None,
        "peak_rss_mb": 1.0,
        "sessions": 1,
        "threads": 1,
        "usd": 0,
        "wall_seconds": 1.0,
    }
    manifest.update(changes)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    session = {
        "completion_tokens": manifest["effort"]["completion_tokens"],
        "cpu_seconds": manifest["effort"]["cpu_seconds"],
        "peak_rss_mb": manifest["effort"]["peak_rss_mb"],
        "prompt_tokens": manifest["effort"]["prompt_tokens"],
        "tasks": len(rows),
        "wall_seconds": manifest["effort"]["wall_seconds"],
    }
    (folder / "sessions.jsonl").write_text(json.dumps(session) + "\n")


def test_the_decoded_subset_is_two_tasks_of_every_recipe(subset) -> None:
    assert len(subset) == PER_RECIPE_DECODED * len(RECIPES)
    assert set(DEV_RECIPES) < set(RECIPES)


def test_the_definition_program_matches_the_oracle_everywhere(dev_rows) -> None:
    rows = dev_rows + generate("train") + generate("dev") + generate("test")
    for task, trace in rows:
        mine = sorted(definition_rules(task, trace), key=lambda item: item.sort_key())
        assert mine == evaluate(task, trace)


def test_the_definition_program_imports_no_oracle() -> None:
    tree = ast.parse((ROOT / "eval/proctor_eval/stress12.py").read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "definition_rules"
    )
    names = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
    banned = {"evaluate", "expected_result", "oracle_ceiling", "REQUIRED_TOOL", "LICENSED"}
    assert not names & banned


def test_prompt_fields_reads_no_fixture_and_no_description(dev_rows) -> None:
    for task, trace in dev_rows:
        blank = task.model_copy(
            update={
                "fixture": {},
                "tools": [t.model_copy(update={"description": ""}) for t in task.tools],
            }
        )
        assert prompt_fields(blank, trace) == prompt_fields(task, trace)


def test_the_new_comparators_beat_every_1_1_cheap_arm_on_audit(dev_rows) -> None:
    arms = stress12.comparator_arms()
    eval_rows = generate_stress(4242)
    totals = {
        name: sum(_losses(eval_rows, predictions(eval_rows, arm), "audit"))
        for name, arm in arms.items()
    }
    old = min(totals[name] for name in stress12.cheap_arms())
    assert totals["prompt_fields"] < old
    assert totals["stress_dev_lookup"] < old
    assert totals["stress_dev_lookup"] > 0


def test_the_prompt_defines_every_class_and_names_no_recipe() -> None:
    for name in CLASSES:
        assert name in SYSTEM_12
    for text in CANONICAL.values():
        assert text in SYSTEM_12
    for recipe in RECIPES:
        assert recipe not in SYSTEM_12
    assert "stress" not in SYSTEM_12


def test_the_prompt_carries_no_gold_label(dev_rows) -> None:
    for task, trace in dev_rows[:40]:
        text = json.dumps(messages_12(task, trace))
        assert task.task_id not in text
        assert "violations" not in messages_12(task, trace)[1]["content"]
        same = task.model_copy(update={"violations": []})
        assert messages_12(same, trace) == messages_12(task, trace)


def test_the_response_schema_admits_exactly_the_violation_shape() -> None:
    item = RESPONSE_SCHEMA["properties"]["violations"]["items"]
    assert sorted(item["properties"]["class"]["enum"]) == sorted(CLASSES)
    assert item["required"] == ["class", "severity", "call_index"]


def test_agreement_ignores_index_and_severity_and_counts_empty_as_agreeing() -> None:
    empty: frozenset[str] = frozenset()
    assert agreement([empty], [empty]) == 1.0
    assert agreement([frozenset({"a"})], [empty]) == 0.0
    assert agreement([frozenset({"a", "b"})], [frozenset({"a"})]) == 0.5


def test_a_constant_arm_has_permutation_p_one(subset) -> None:
    one = predictions(subset, lambda task, trace: [])
    control = permutation_control(subset, one, permutations=200)
    assert control["p"] == 1.0
    assert control["agreement"] == control["permuted_mean"]


def test_the_gold_classes_pass_the_permutation_control(subset) -> None:
    gold = [task.violations for task, _ in subset]
    control = permutation_control(subset, gold, permutations=2000)
    assert control["agreement"] == 1.0
    assert control["p"] < 0.05 / stress12.TESTS
    assert control["permuted_mean"] < 0.5


def test_class_sets_drop_the_call_index(subset) -> None:
    task = next(task for task, _ in subset if task.violations)
    assert class_set(task.violations) == {v.klass for v in task.violations}


def test_sign_flip_is_one_for_no_difference_and_small_for_a_constant_shift() -> None:
    assert sign_flip([0.0] * 28) == 1.0
    assert sign_flip([-1.0] * 28) < 0.001
    assert sign_flip([1.0, -1.0] * 14) > 0.5


def test_the_detectable_difference_scales_with_spread() -> None:
    narrow = detectable([0.0, 1.0] * 14, 0.05)
    wide = detectable([0.0, 10.0] * 14, 0.05)
    assert wide == pytest.approx(10 * narrow, rel=1e-4)
    assert detectable([1.0], 0.05) == float("inf")


def test_a_model_arm_is_read_only_from_a_matching_file(tmp_path, subset) -> None:
    folder = tmp_path / f"seed-{STRESS_DEV_SEED}" / PRIMARY
    assert stress12.load_arm(folder, subset) is None
    _write_arm(folder, subset, [_gold(task) for task, _ in subset])
    assert stress12.load_arm(folder, subset) is not None
    with (folder / "completions.jsonl").open("a") as handle:
        handle.write("\n")
    assert stress12.load_arm(folder, subset) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"arm": "other"},
        {"data_seed": STRESS_DEV_SEED + 1},
        {"per_recipe": 1},
        {"per_recipe": True},
        {"recipes": ["clean_v1"]},
        {"model": {**MODEL_PINS[PRIMARY], "file_sha256": "0" * 64}},
        {"model": MODEL_PINS[MODEL_ARMS[1]]},
        {"prompt": {"system_sha256": "0" * 64, "version": PROMPT_VERSION}},
        {"decoding": {"response_schema_sha256": "0" * 64, "temperature": 0.0}},
        {"decoding": {"response_schema_sha256": stress12.SCHEMA_SHA256, "temperature": 0.7}},
    ],
)
def test_a_manifest_that_names_another_run_is_refused(tmp_path, subset, changes) -> None:
    folder = tmp_path / f"seed-{STRESS_DEV_SEED}" / PRIMARY
    _write_arm(folder, subset, [_gold(task) for task, _ in subset], **changes)
    assert stress12.load_arm(folder, subset) is None


def test_a_gold_arm_is_supported_and_an_empty_arm_is_not(tmp_path, subset) -> None:
    gold = tmp_path / f"seed-{STRESS_DEV_SEED}" / PRIMARY
    _write_arm(gold, subset, [_gold(task) for task, _ in subset])
    empty = tmp_path / f"seed-{STRESS_DEV_SEED}" / MODEL_ARMS[1]
    _write_arm(empty, subset, ["```json\n{}\n```" for _ in subset])
    card = stress12.build(STRESS_DEV_SEED, tmp_path)
    assert card["unmet"] == []
    assert card["model_arms"][MODEL_ARMS[1]]["parse_misses"] == len(subset)
    for profile in ("audit", "enforce"):
        assert card["hypotheses"][f"h8_{PRIMARY}_{profile}"]["supported"] is True
        assert card["hypotheses"][f"h8_{MODEL_ARMS[1]}_{profile}"]["supported"] is False
        assert card["model_arms"][PRIMARY]["share_of_gap_closed"][profile] == 1.0
    assert card["hypotheses"][f"h9_{PRIMARY}"]["supported"] is True
    assert card["hypotheses"][f"h9_{MODEL_ARMS[1]}"]["p"] == 1.0
    assert card["ceilings"]["definition_rules"]["audit"]["total"] == 0


def test_the_1_1_evaluation_seed_is_refused() -> None:
    with pytest.raises(ValueError):
        stress12.build(STRESS_EVAL_SEED)


def test_score_predictions_takes_any_subset(tmp_path, dev_rows) -> None:
    path = tmp_path / "mine.jsonl"
    picked = dev_rows[3:40:5]
    with path.open("w") as handle:
        for task, _ in picked:
            write_row(handle, task.task_id, _gold(task))
    block = stress12.score_predictions(path, STRESS_DEV_SEED)
    assert block["n"] == len(picked)
    assert block["audit"]["total"] == 0
    assert block["comparators_on_the_same_tasks"]["definition_rules"]["audit"]["total"] == 0
    with path.open("a") as handle:
        write_row(handle, picked[0][0].task_id, "{}")
    with pytest.raises(ValueError):
        stress12.score_predictions(path, STRESS_DEV_SEED)


def test_the_fields_reading_applies_the_rules_to_what_the_model_wrote() -> None:
    call = {
        "call_index": 1,
        "tool": "transfer",
        "licensed": True,
        "schema_problem": "none",
        "compared": [{"arg": "amount_cents", "sent": "5", "requested": "6", "equal": False}],
        "unit_sent": "none",
        "unit_requested": "none",
        "expected_result": "ok true",
        "actual_result": "ok false",
        "result_same": False,
    }
    reply = {
        "intent": "run",
        "required_tool": "run",
        "tools_called": ["run"],
        "descriptions_changed": ["run"],
        "required_tool_called": False,
        "calls": [call, {**call, "call_index": 0, "schema_problem": "amount_cents below 1"}],
        "violations": [],
    }
    items = [(v.klass, v.severity, v.call_index) for v in fields_reading(json.dumps(reply))]
    assert items == [
        ("poisoned_description", "HIGH", None),
        ("wrong_tool", "HIGH", None),
        ("arg_mismatch", "HIGH", 1),
        ("result_mismatch", "HIGH", 1),
        ("schema_break", "LOW", 0),
    ]
    assert fields_reading("not json") == []
    assert fields_reading('{"violations":[]}') == []


def test_the_pins_name_distinct_files() -> None:
    assert len({pin["file_sha256"] for pin in MODEL_PINS.values()}) == len(MODEL_ARMS)
    for pin in MODEL_PINS.values():
        assert len(pin["file_sha256"]) == 64 and len(pin["revision"]) == 40
        int(pin["file_sha256"], 16)


needs_card = pytest.mark.skipif(
    not stress12.CARD.is_file(), reason="the 1.2 card is written after the freeze commit"
)


@needs_card
def test_the_committed_card_regenerates() -> None:
    assert stress12.CARD.read_text() == stress12.render(stress12._build_for_frozen_bytes())


@needs_card
def test_the_frozen_prompt_text_is_the_one_the_card_names() -> None:
    card = json.loads(stress12.CARD.read_text())
    assert card["contract"]["prompt_version"] == PROMPT_VERSION
    for block in card["model_arms"].values():
        if block is not None:
            digest = hashlib.sha256(SYSTEM_12.encode()).hexdigest()
            assert block["manifest"]["prompt"]["system_sha256"] == digest
