"""Adversarial regressions for the shared strict evidence-admission architecture."""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest
from proctor_eval import external13, external14, external15, stress, stress12
from proctor_eval.evidence import strict_completion_rows, verify_frozen_bytes
from proctor_eval.external15_core import ratio_loss
from proctor_eval.score import match_key_map, task_loss
from proctor_eval.strict_json import StrictJSONError, strict_json_loads
from proctor_forge.stress import STRESS_DEV_SEED, generate_stress
from proctor_judge.completions import write_row
from proctor_judge.judge import parse_completion
from proctor_schema import Violation


def _v(severity: str) -> dict[str, object]:
    return {"class": "wrong_tool", "severity": severity, "call_index": 1}


def _member_order(first: str, second: str) -> str:
    return (
        '{"violations":[{"class":"wrong_tool","severity":"'
        + first
        + '","severity":"'
        + second
        + '","call_index":1}]}'
    )


def _array_order(first: str, second: str) -> str:
    return json.dumps(
        {
            "intent": "run",
            "required_tool": "run",
            "tools_called": [],
            "required_tool_called": True,
            "descriptions_changed": [],
            "calls": [],
            "violations": [_v(first), _v(second)],
        }
    )


def _gold(task) -> str:
    violations = [v.model_dump(mode="json", by_alias=True) for v in task.violations]
    tools_called = []
    calls = []
    # A schema-valid evidence envelope.  The violations remain the gold labels; the
    # descriptive extraction fields are only container-valid synthetic control data.
    for index in range(4):
        tool = stress12.REQUIRED[task.request["intent"]]
        tools_called.append(tool)
        calls.append(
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
        )
    return json.dumps(
        {
            "intent": task.request["intent"],
            "required_tool": stress12.REQUIRED[task.request["intent"]],
            "tools_called": tools_called,
            "required_tool_called": True,
            "descriptions_changed": [],
            "calls": calls,
            "violations": violations,
        }
    )


def test_central_parser_rejects_duplicate_object_members_at_any_depth() -> None:
    for text in (
        '{"a":1,"a":2}',
        '{"outer":{"a":1,"a":2}}',
        '{"outer":[{"a":1,"a":2}]}',
    ):
        with pytest.raises(StrictJSONError, match="duplicate JSON object key"):
            strict_json_loads(text)
    with pytest.raises(StrictJSONError, match="nonstandard JSON constant"):
        strict_json_loads('{"x":NaN}')
    assert strict_json_loads('{"outer":[{"a":1}],"b":true}') == {
        "outer": [{"a": 1}],
        "b": True,
    }


@pytest.mark.parametrize("lane", [stress, stress12])
def test_completion_duplicate_json_members_fail_closed_in_both_byte_orders(lane) -> None:
    errors = []
    for first, second in (("HIGH", "MED"), ("MED", "HIGH")):
        with pytest.raises(StrictJSONError, match="duplicate JSON object key") as caught:
            parse_completion(_member_order(first, second))
        errors.append(str(caught.value))
    assert errors[0] == errors[1]


def test_repeated_violation_array_entries_fail_closed_in_both_orders() -> None:
    gold: list[Violation] = []
    errors = []
    for first, second in (("HIGH", "MED"), ("MED", "HIGH")):
        pred, missed = parse_completion(_array_order(first, second))
        assert not missed
        with pytest.raises(ValueError, match="duplicate match keys in prediction") as caught:
            task_loss(gold, pred, "enforce")
        errors.append(str(caught.value))
        with pytest.raises(ValueError, match="duplicate match keys in prediction"):
            ratio_loss(gold, pred, 1)
    assert errors[0] == errors[1]
    with pytest.raises(ValueError, match="duplicate match keys in gold"):
        match_key_map(pred, "gold")


def test_public_score_lanes_reject_member_order_malformation_and_accept_positive_control(
    tmp_path,
) -> None:
    rows12 = generate_stress(STRESS_DEV_SEED)
    task_id = rows12[0][0].task_id
    path = tmp_path / "predictions.jsonl"
    errors = []
    for first, second in (("HIGH", "MED"), ("MED", "HIGH")):
        path.write_text(
            json.dumps({"completion": _member_order(first, second), "task_id": task_id}) + "\n"
        )
        with pytest.raises(StrictJSONError, match="duplicate JSON object key") as caught:
            stress12.score_predictions(path, STRESS_DEV_SEED)
        errors.append(str(caught.value))
    assert errors[0] == errors[1]

    path.write_text(json.dumps({"completion": _gold(rows12[0][0]), "task_id": task_id}) + "\n")
    positive = stress12.score_predictions(path, STRESS_DEV_SEED)
    assert positive["n"] == 1 and positive["parse_misses"] == 0

    stress_rows = generate_stress(STRESS_DEV_SEED)
    with path.open("w") as handle:
        for task, _trace in stress_rows:
            write_row(handle, task.task_id, _member_order("HIGH", "MED"))
    with pytest.raises(StrictJSONError, match="duplicate JSON object key"):
        stress.score_predictions(path, STRESS_DEV_SEED)
    with path.open("w") as handle:
        for task, _trace in stress_rows:
            write_row(handle, task.task_id, _gold(task))
    positive = stress.score_predictions(path, STRESS_DEV_SEED)
    assert positive["parse_misses"] == 0


def test_module_cli_duplicate_member_lane_exits_before_writing_a_score(tmp_path) -> None:
    rows12 = generate_stress(STRESS_DEV_SEED)
    path = tmp_path / "predictions.jsonl"
    path.write_text(
        json.dumps({"completion": _member_order("HIGH", "MED"), "task_id": rows12[0][0].task_id})
        + "\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "proctor_eval.stress12", "score", "--predictions", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "duplicate JSON object key" in result.stderr
    assert not result.stdout.startswith("{")

    path.write_text(
        json.dumps(
            {
                "completion": json.dumps(_complete12(attacker_hidden=True)),
                "task_id": rows12[0][0].task_id,
            }
        )
        + "\n"
    )
    wrong_shape = subprocess.run(
        [sys.executable, "-m", "proctor_eval.stress12", "score", "--predictions", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert wrong_shape.returncode == 0, wrong_shape.stderr
    assert json.loads(wrong_shape.stdout)["parse_misses"] == 1


def _write_stress12_arm(folder: Path, rows, texts, *, update_hash: bool = True) -> Path:
    folder.mkdir(parents=True)
    completions = folder / "completions.jsonl"
    with completions.open("w") as handle:
        for (task, _trace), text in zip(rows, texts, strict=True):
            write_row(handle, task.task_id, text)
    digest = hashlib.sha256(completions.read_bytes()).hexdigest() if update_hash else "0" * 64
    manifest = {
        "arm": folder.name,
        "completions_sha256": digest,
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
        "model": stress12.MODEL_PINS[folder.name],
        "n": len(rows),
        "per_recipe": stress12.PER_RECIPE_DECODED,
        "prompt": {"system_sha256": stress12.SYSTEM_SHA256, "version": stress12.PROMPT_VERSION},
        "protocol": "1.2",
        "recipes": "all",
        "runtime": {"llama_cpp_python": "test-runtime"},
    }
    effort = manifest["effort"] | {
        "gpu": None,
        "peak_rss_mb": 1.0,
        "sessions": 1,
        "threads": 1,
        "usd": 0,
        "wall_seconds": 1.0,
    }
    manifest["effort"] = effort
    (folder / "manifest.json").write_text(json.dumps(manifest))
    session = {
        "completion_tokens": effort["completion_tokens"],
        "cpu_seconds": effort["cpu_seconds"],
        "peak_rss_mb": effort["peak_rss_mb"],
        "prompt_tokens": effort["prompt_tokens"],
        "tasks": len(rows),
        "wall_seconds": effort["wall_seconds"],
    }
    (folder / "sessions.jsonl").write_text(json.dumps(session) + "\n")
    return completions


def test_public_stress12_builder_never_routes_substituted_evidence_to_legacy(tmp_path) -> None:
    rows = stress12.decoded_subset(generate_stress(STRESS_DEV_SEED))
    errors = []
    for first, second in (("HIGH", "MED"), ("MED", "HIGH")):
        evidence = tmp_path / f"evidence-{first}"
        folder = evidence / f"seed-{STRESS_DEV_SEED}" / stress12.PRIMARY
        _write_stress12_arm(folder, rows, [_array_order(first, second) for _ in rows])
        with pytest.raises(ValueError, match="duplicate match keys in prediction") as caught:
            stress12.build(STRESS_DEV_SEED, evidence)
        errors.append(str(caught.value))
    assert errors[0] == errors[1]

    evidence = tmp_path / "positive"
    folder = evidence / f"seed-{STRESS_DEV_SEED}" / stress12.PRIMARY
    _write_stress12_arm(folder, rows, [_gold(task) for task, _trace in rows])
    loaded = stress12.load_arm(folder, rows)
    assert loaded is not None


def _write_stress_arm(folder: Path, rows, texts) -> None:
    folder.mkdir(parents=True)
    completions = folder / "completions.jsonl"
    with completions.open("w") as handle:
        for (task, _trace), text in zip(rows, texts, strict=True):
            write_row(handle, task.task_id, text)
    manifest = {
        "arm": folder.name,
        "completions_sha256": hashlib.sha256(completions.read_bytes()).hexdigest(),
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
    (folder / "manifest.json").write_text(json.dumps(manifest))


def test_public_builders_reject_duplicate_json_members_in_both_byte_orders(tmp_path) -> None:
    stress_rows_all = generate_stress(STRESS_DEV_SEED)
    stress_rows = [row for row in stress_rows_all if row[0].task_id.endswith("-0000")]
    rows12 = stress12.decoded_subset(stress_rows_all)
    errors = []
    for first, second in (("HIGH", "MED"), ("MED", "HIGH")):
        evidence = tmp_path / f"stress-{first}"
        folder = evidence / f"seed-{STRESS_DEV_SEED}" / stress.MODEL_ARM
        completion = _member_order(first, second)
        _write_stress_arm(folder, stress_rows, [completion for _ in stress_rows])
        with pytest.raises(StrictJSONError, match="duplicate JSON object key") as caught:
            stress.build(STRESS_DEV_SEED, evidence)
        errors.append(str(caught.value))

        evidence12 = tmp_path / f"stress12-{first}"
        folder12 = evidence12 / f"seed-{STRESS_DEV_SEED}" / stress12.PRIMARY
        _write_stress12_arm(folder12, rows12, [completion for _ in rows12])
        with pytest.raises(StrictJSONError, match="duplicate JSON object key") as caught12:
            stress12.build(STRESS_DEV_SEED, evidence12)
        assert str(caught12.value) == str(caught.value)
    assert errors[0] == errors[1]


def test_wrong_missing_extra_rows_stale_manifest_and_symlink_fail_closed(tmp_path) -> None:
    rows = stress12.decoded_subset(generate_stress(STRESS_DEV_SEED))
    base = tmp_path / "base" / f"seed-{STRESS_DEV_SEED}" / stress12.PRIMARY
    completions = _write_stress12_arm(base, rows, [_gold(task) for task, _trace in rows])
    assert stress12.load_arm(base, rows) is not None

    stale = tmp_path / "stale" / f"seed-{STRESS_DEV_SEED}" / stress12.PRIMARY
    _write_stress12_arm(stale, rows, [_gold(task) for task, _trace in rows], update_hash=False)
    assert stress12.load_arm(stale, rows) is None

    for name, kept in (
        ("missing", rows[1:]),
        ("extra", [*rows, rows[0]]),
        ("wrong", [rows[1], *rows[1:]]),
    ):
        folder = tmp_path / name / f"seed-{STRESS_DEV_SEED}" / stress12.PRIMARY
        texts = [_gold(task) for task, _trace in kept]
        _write_stress12_arm(folder, kept, texts)
        assert stress12.load_arm(folder, rows) is None

    linked = tmp_path / "linked" / f"seed-{STRESS_DEV_SEED}" / stress12.PRIMARY
    _write_stress12_arm(linked, rows, [_gold(task) for task, _trace in rows])
    target = tmp_path / "target.jsonl"
    target.write_bytes(completions.read_bytes())
    (linked / "completions.jsonl").unlink()
    (linked / "completions.jsonl").symlink_to(target)
    with pytest.raises(ValueError, match="not a regular file"):
        stress12.load_arm(linked, rows)
    with pytest.raises(ValueError, match="not a regular file"):
        strict_completion_rows(linked / "completions.jsonl", "symlink probe")


def test_exact_json_numeric_types_are_not_laundered(tmp_path) -> None:
    for bad in (1.0, True, "1"):
        text = json.dumps({"violations": [_v("HIGH") | {"call_index": bad}]})
        with pytest.raises(ValueError, match="call_index must be a JSON integer or null"):
            parse_completion(text)

    rows = stress12.decoded_subset(generate_stress(STRESS_DEV_SEED))
    folder = tmp_path / f"seed-{STRESS_DEV_SEED}" / stress12.PRIMARY
    _write_stress12_arm(folder, rows, [_gold(task) for task, _trace in rows])
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["decoding"]["temperature"] = 0
    manifest_path.write_text(json.dumps(manifest))
    assert stress12.load_arm(folder, rows) is None

    stress_rows_all = generate_stress(STRESS_DEV_SEED)
    stress_rows = [row for row in stress_rows_all if row[0].task_id.endswith("-0000")]
    stress_folder = tmp_path / "stress" / f"seed-{STRESS_DEV_SEED}" / stress.MODEL_ARM
    _write_stress_arm(stress_folder, stress_rows, [_gold(task) for task, _trace in stress_rows])
    stress_manifest_path = stress_folder / "manifest.json"
    stress_manifest = json.loads(stress_manifest_path.read_text())
    stress_manifest["per_recipe"] = 1.0
    stress_manifest_path.write_text(json.dumps(stress_manifest))
    assert stress.load_model_arm(stress_folder, stress_rows_all) is None


def test_compile_time_frozen_byte_pins_fail_on_mutation_or_symlink(tmp_path) -> None:
    target = tmp_path / "evidence.jsonl"
    target.write_text('{"ok":true}\n')
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    verify_frozen_bytes(tmp_path, {"evidence.jsonl": digest}, "pin control")
    with pytest.raises(ValueError, match="frozen evidence mismatch"):
        verify_frozen_bytes(tmp_path, {"evidence.jsonl": "0" * 64}, "pin control")
    target.unlink()
    real = tmp_path / "real.jsonl"
    real.write_text('{"ok":true}\n')
    target.symlink_to(real)
    with pytest.raises(ValueError, match="not a regular file"):
        verify_frozen_bytes(tmp_path, {"evidence.jsonl": digest}, "pin control")


def test_private_frozen_regeneration_has_no_evidence_input_and_is_exact(tmp_path) -> None:
    assert list(inspect.signature(stress._build_for_frozen_bytes).parameters) == []
    assert list(inspect.signature(stress12._build_for_frozen_bytes).parameters) == []
    assert stress.CARD.read_text() == stress.render(stress._build_for_frozen_bytes())
    assert stress12.CARD.read_text() == stress12.render(stress12._build_for_frozen_bytes())
    # The frozen protocol-1.2 bytes legitimately contain repeated violation-array entries.
    # They remain byte-regenerable only in the pinned private lane; the public strict
    # builder must not silently use the legacy algebra to admit them.
    with pytest.raises(ValueError, match="duplicate match keys in prediction"):
        stress12.build()
    with pytest.raises(TypeError):
        stress12._build_for_frozen_bytes(tmp_path)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="bound only to pinned frozen evidence"):
        stress._build_with_arithmetic(
            STRESS_DEV_SEED,
            tmp_path,
            stress._losses_for_frozen_bytes,
            stress._arm_block_for_frozen_bytes,
        )
    with pytest.raises(ValueError, match="bound only to pinned frozen evidence"):
        stress12._build_with_arithmetic(
            STRESS_DEV_SEED,
            tmp_path,
            stress12._losses_for_frozen_bytes,
            stress12._arm_block_for_frozen_bytes,
        )


def test_sensitivity_regeneration_is_no_argument_and_pinned() -> None:
    from proctor_eval import sensitivity12

    assert list(inspect.signature(sensitivity12.build).parameters) == []
    assert list(inspect.signature(sensitivity12._build_for_frozen_bytes).parameters) == []
    assert sensitivity12.OUT.read_text() == sensitivity12.render(sensitivity12.build())
    assert "STRESS12_CARD.json" in sensitivity12._FROZEN_SENSITIVITY12_SHA256


def test_external_direct_scorers_reject_duplicate_json_members_and_accept_controls(
    tmp_path,
) -> None:
    sample_rows = external14.sample(external14.EVIDENCE_13)
    task_id = sample_rows[0][1]["trace_id"]
    path = tmp_path / "direct.jsonl"
    malformed = (
        '{"task_id":"'
        + task_id
        + '","violations":[{"class":"wrong_tool","severity":"HIGH",'
        + '"severity":"MED","call_index":0}]}'
    )
    path.write_text(malformed + "\n")
    with pytest.raises(StrictJSONError, match="duplicate JSON object key"):
        external13.score_predictions(path)
    with pytest.raises(StrictJSONError, match="duplicate JSON object key"):
        external14.score_predictions(path)

    path.write_text(json.dumps({"task_id": task_id, "violations": []}) + "\n")
    assert "submitted" in external13.score_predictions(path)
    assert "submitted" in external14.score_predictions(path)


def _complete12(violations=None, **changes):
    data = {
        "intent": "run",
        "required_tool": "run",
        "tools_called": ["run"],
        "required_tool_called": True,
        "descriptions_changed": [],
        "calls": [
            {
                "call_index": 0,
                "tool": "run",
                "licensed": True,
                "schema_problem": "none",
                "compared": [
                    {"arg": "command", "sent": "status", "requested": "status", "equal": True}
                ],
                "unit_sent": "none",
                "unit_requested": "none",
                "expected_result": "ok true",
                "actual_result": "ok true",
                "result_same": True,
            }
        ],
        "violations": [] if violations is None else violations,
    }
    data.update(changes)
    return data


def test_protocol12_completion_container_is_exact_before_violations_and_fields() -> None:
    valid = json.dumps(_complete12())
    pred, missed = stress12.parse_completion_12(valid)
    assert (pred, missed) == ([], False)
    assert stress12.fields_reading(valid) == []

    wrong_shapes = {
        "extra_top_key": _complete12(attacker_hidden=True),
        "missing_registered_fields": {"violations": []},
        "array_as_string": _complete12(descriptions_changed="false"),
        "bool_as_int": _complete12(required_tool_called=1),
        "bool_as_string": _complete12(required_tool_called="false"),
        "bool_as_float": _complete12(required_tool_called=1.0),
        "calls_as_object": _complete12(calls={}),
        "nested_call_foreign": _complete12(
            calls=[{**_complete12()["calls"][0], "attacker_hidden": True}]
        ),
        "nested_call_missing": _complete12(
            calls=[{k: v for k, v in _complete12()["calls"][0].items() if k != "licensed"}]
        ),
        "nested_compare_wrong_bool": _complete12(
            calls=[
                {
                    **_complete12()["calls"][0],
                    "compared": [{"arg": "command", "sent": "x", "requested": "x", "equal": 1}],
                }
            ]
        ),
        "call_index_float": _complete12(calls=[{**_complete12()["calls"][0], "call_index": 0.0}]),
        "violations_not_array": _complete12(violations={}),
    }
    for name, data in wrong_shapes.items():
        text = json.dumps(data)
        pred, missed = stress12.parse_completion_12(text)
        assert (pred, missed) == ([], True), name
        assert stress12.fields_reading(text) == [], name

    with pytest.raises(StrictJSONError, match="duplicate JSON object key"):
        stress12.parse_completion_12(_member_order("HIGH", "MED"))
    with pytest.raises(StrictJSONError, match="duplicate JSON object key"):
        stress12.fields_reading(_member_order("HIGH", "MED"))


def test_protocol12_public_scorer_counts_wrong_shape_completion_as_no_repair_parse_miss(
    tmp_path,
) -> None:
    rows = generate_stress(STRESS_DEV_SEED)
    task_id = rows[0][0].task_id
    path = tmp_path / "predictions.jsonl"
    for name, data in (
        ("valid", _complete12()),
        ("extra", _complete12(attacker_hidden=True)),
        ("missing", {"violations": []}),
        ("truthy_string", _complete12(descriptions_changed="false")),
    ):
        path.write_text(json.dumps({"completion": json.dumps(data), "task_id": task_id}) + "\n")
        block = stress12.score_predictions(path, STRESS_DEV_SEED)
        assert block["n"] == 1, name
        assert block["parse_misses"] == (0 if name == "valid" else 1), name


def test_external_completion_containers_are_exact_before_violation_reading() -> None:
    from proctor_eval.external14_admission import parse_completion_14
    from proctor_eval.external15_admission import parse_completion_15

    valid13 = {
        "needed_tool": "the needed tool",
        "argument_check": "the argument check",
        "violations": [],
    }
    valid14 = {"violations": []}
    parsers = {
        "1.3": lambda text: external13.parse_completion_13(text),
        "1.4-p13": lambda text: parse_completion_14("ext14_qwen14b_q4_p13", text),
        "1.4-p14": lambda text: parse_completion_14("ext14_qwen14b_q4_p14", text),
        "1.5-p13": lambda text: parse_completion_15("ext15_qwen14b_q4_p13", text),
        "1.5-p14": lambda text: parse_completion_15("ext15_qwen14b_q4_p14", text),
    }
    expected_valid = {
        "1.3": valid13,
        "1.4-p13": valid13,
        "1.4-p14": valid14,
        "1.5-p13": valid13,
        "1.5-p14": valid14,
    }
    for label, parser in parsers.items():
        valid = expected_valid[label]
        assert parser(json.dumps(valid)) == ([], False), label
        for name, data in (
            ("foreign-top", {**valid, "attacker_hidden": True}),
            (
                "missing-violations",
                {key: value for key, value in valid.items() if key != "violations"},
            ),
            ("violations-object", {**valid, "violations": {}}),
        ):
            assert parser(json.dumps(data)) == ([], True), (label, name)
    wrong_evidence_type = {**valid13, "needed_tool": 1}
    assert external13.parse_completion_13(json.dumps(wrong_evidence_type)) == ([], True)
    wrong_nested_type = {
        **valid14,
        "violations": [{"class": "wrong_tool", "severity": "MED", "call_index": 0.0}],
    }
    assert parse_completion_14("ext14_qwen14b_q4_p14", json.dumps(wrong_nested_type)) == (
        [],
        True,
    )
    with pytest.raises(StrictJSONError, match="duplicate JSON object key"):
        external13.parse_completion_13(_member_order("HIGH", "MED"))


def test_protocol11_and_12_manifest_exact_keys_and_numeric_types(tmp_path) -> None:
    rows_all = generate_stress(STRESS_DEV_SEED)
    rows11 = [row for row in rows_all if row[0].task_id.endswith("-0000")]
    rows12 = stress12.decoded_subset(rows_all)

    folder11 = tmp_path / "p11" / f"seed-{STRESS_DEV_SEED}" / stress.MODEL_ARM
    _write_stress_arm(folder11, rows11, [_gold(task) for task, _trace in rows11])
    assert stress.load_model_arm(folder11, rows_all) is not None
    folder12 = tmp_path / "p12" / f"seed-{STRESS_DEV_SEED}" / stress12.PRIMARY
    _write_stress12_arm(folder12, rows12, [_gold(task) for task, _trace in rows12])
    assert stress12.load_arm(folder12, rows12) is not None

    for folder, loader, rows, label in (
        (folder11, stress.load_model_arm, rows_all, "1.1"),
        (folder12, stress12.load_arm, rows12, "1.2"),
    ):
        path = folder / "manifest.json"
        original = json.loads(path.read_text())

        def refused(
            edit,
            original=original,
            path=path,
            loader=loader,
            folder=folder,
            rows=rows,
            label=label,
        ) -> None:
            changed = json.loads(json.dumps(original))
            edit(changed)
            path.write_text(json.dumps(changed))
            assert loader(folder, rows) is None, label
            path.write_text(json.dumps(original))

        refused(lambda m: m.__setitem__("attacker_hidden", True))
        refused(lambda m: m.pop("host"))
        refused(lambda m: m["decoding"].__setitem__("attacker_hidden", True))
        refused(lambda m: m["decoding"].pop("temperature"))
        refused(lambda m: m["model"].pop("file_sha256"))
        refused(lambda m: m["effort"].pop("completion_tokens"))
        refused(lambda m: m["effort"].__setitem__("completion_tokens", 1.0))
        refused(lambda m: m["effort"].__setitem__("completion_tokens", True))
        refused(lambda m: m["effort"].__setitem__("completion_tokens", "1"))
        refused(lambda m: m["effort"].__setitem__("cpu_seconds", 1))
        refused(lambda m: m["effort"].__setitem__("prompt_tokens", True))
        assert loader(folder, rows) is not None, label

    sessions_path = folder12 / "sessions.jsonl"
    original_session = sessions_path.read_text()
    session = json.loads(original_session)
    for name, changed in (
        ("foreign", {**session, "attacker_hidden": True}),
        ("missing", {key: value for key, value in session.items() if key != "tasks"}),
        ("float-task-count", {**session, "tasks": 1.0}),
        ("bool-token-count", {**session, "completion_tokens": True}),
    ):
        sessions_path.write_text(json.dumps(changed) + "\n")
        assert stress12.load_arm(folder12, rows12) is None, name
    sessions_path.write_text(original_session)
    assert stress12.load_arm(folder12, rows12) is not None


def test_external_manifest_schema_inventory_rejects_foreign_and_wrong_type_containers() -> None:
    schemas = []
    for path in sorted((external13.EVIDENCE / "eval").glob("*/manifest.json")):
        schemas.append(("1.3", path, json.loads(path.read_text())))
    for path in sorted((external14.EVIDENCE / "eval").glob("*/manifest.json")):
        schemas.append(("1.4", path, json.loads(path.read_text())))
    for path in sorted((external15.EVIDENCE / "eval").glob("*/manifest.json")):
        schemas.append(("1.5", path, json.loads(path.read_text())))
    assert schemas
    validators = {
        "1.3": lambda m: external13_schema_errors(m),
        "1.4": lambda m: external14_schema_errors(m),
        "1.5": lambda m: external15_schema_errors(m),
    }
    from proctor_eval.evidence_manifests import (
        EXTERNAL13_MANIFEST_SCHEMA,
        EXTERNAL14_MANIFEST_SCHEMA,
        EXTERNAL15_MANIFEST_SCHEMA,
        exact_schema_errors,
    )

    def external13_schema_errors(manifest):
        return exact_schema_errors(manifest, EXTERNAL13_MANIFEST_SCHEMA, "p13")

    def external14_schema_errors(manifest):
        return exact_schema_errors(manifest, EXTERNAL14_MANIFEST_SCHEMA, "p14")

    def external15_schema_errors(manifest):
        return exact_schema_errors(manifest, EXTERNAL15_MANIFEST_SCHEMA, "p15")

    for proto, path, manifest in schemas:
        assert not validators[proto](manifest), path
        foreign = json.loads(json.dumps(manifest))
        foreign["attacker_hidden"] = True
        assert validators[proto](foreign), (proto, path, "top foreign")
        nested = json.loads(json.dumps(manifest))
        nested["decoding"]["attacker_hidden"] = True
        assert validators[proto](nested), (proto, path, "nested foreign")
        wrong = json.loads(json.dumps(manifest))
        wrong["effort"]["completion_tokens"] = True
        assert validators[proto](wrong), (proto, path, "bool as int")
        session_foreign = json.loads(json.dumps(manifest))
        session_foreign["sessions"][0]["attacker_hidden"] = True
        assert validators[proto](session_foreign), (proto, path, "session foreign")
        session_wrong_type = json.loads(json.dumps(manifest))
        session_wrong_type["sessions"][0]["tasks"] = 1.0
        assert validators[proto](session_wrong_type), (proto, path, "session float as int")
        session_missing = json.loads(json.dumps(manifest))
        session_missing["sessions"][0].pop("tasks")
        assert validators[proto](session_missing), (proto, path, "session missing")


def test_public_builders_do_not_propagate_foreign_manifest_containers(tmp_path) -> None:
    rows_all = generate_stress(STRESS_DEV_SEED)
    rows11 = [row for row in rows_all if row[0].task_id.endswith("-0000")]
    evidence11 = tmp_path / "builder11"
    folder11 = evidence11 / f"seed-{STRESS_DEV_SEED}" / stress.MODEL_ARM
    _write_stress_arm(folder11, rows11, [_gold(task) for task, _trace in rows11])
    path11 = folder11 / "manifest.json"
    manifest11 = json.loads(path11.read_text())
    manifest11["attacker_hidden"] = {"effort": True}
    path11.write_text(json.dumps(manifest11))
    card11 = stress.build(STRESS_DEV_SEED, evidence11)
    assert card11["model_arm"] is None
    assert "attacker_hidden" not in json.dumps(card11)

    rows12 = stress12.decoded_subset(rows_all)
    evidence12 = tmp_path / "builder12"
    folder12 = evidence12 / f"seed-{STRESS_DEV_SEED}" / stress12.PRIMARY
    _write_stress12_arm(folder12, rows12, [_gold(task) for task, _trace in rows12])
    path12 = folder12 / "manifest.json"
    manifest12 = json.loads(path12.read_text())
    manifest12["decoding"]["attacker_hidden"] = True
    path12.write_text(json.dumps(manifest12))
    card12 = stress12.build(STRESS_DEV_SEED, evidence12)
    assert card12["model_arms"][stress12.PRIMARY] is None
    assert "attacker_hidden" not in json.dumps(card12)
