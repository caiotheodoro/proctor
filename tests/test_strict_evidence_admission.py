"""Adversarial regressions for the shared strict evidence-admission architecture."""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest
from proctor_eval import external13, external14, stress, stress12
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
    return json.dumps({"violations": [_v(first), _v(second)]})


def _gold(task) -> str:
    return json.dumps(
        {"violations": [v.model_dump(mode="json", by_alias=True) for v in task.violations]}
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
            "response_schema_sha256": stress12.SCHEMA_SHA256,
            "temperature": 0.0,
        },
        "effort": {"completion_tokens": 1, "cpu_seconds": 1.0, "prompt_tokens": 1},
        "model": stress12.MODEL_PINS[folder.name],
        "per_recipe": stress12.PER_RECIPE_DECODED,
        "prompt": {"system_sha256": stress12.SYSTEM_SHA256, "version": stress12.PROMPT_VERSION},
        "recipes": "all",
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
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
        "model": stress.MODEL_PINS[stress.MODEL_ARM],
        "per_recipe": 1,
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
