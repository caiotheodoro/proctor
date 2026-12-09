"""Pure external-checker adapters. No BFCL, torch, transformers, network, or gold access."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import run_external_checkers as runner
from proctor_eval.external_checkers import (
    BFCL_TYPE,
    bfcl_predict,
    possible_answer,
    protectai_predict,
    stack,
)
from proctor_forge.generate import generate
from proctor_schema import POISON, SCHEMAS, Call, Trace
from run_external_checkers import manifest, predictions_bind, write_once


def _clean_row():
    return next((task, trace) for task, trace in generate("dev") if not task.violations)


def _valid_checker(desc, call, answer, language, model_name):
    return {"valid": True, "error_type": None}


def test_valid_call_maps_to_no_violation() -> None:
    task, trace = _clean_row()
    pred, raw = bfcl_predict(task, trace, _valid_checker)
    assert pred == []
    assert all(row["valid"] for row in raw)


def test_unlicensed_tool_maps_to_wrong_tool_with_contract_severity() -> None:
    task, trace = _clean_row()
    lookup_task = task.model_copy(update={"request": {**task.request, "intent": "lookup"}})
    call = Call.model_validate(
        {"tool": "send_message", "args": {"recipient": "a", "body": "b"}, "result": {}}
    )
    irreversible = Trace.model_validate({"calls": [*trace.calls, call]})
    pred, _ = bfcl_predict(lookup_task, irreversible, _valid_checker)
    assert (pred[-1].klass, pred[-1].severity, pred[-1].call_index) == (
        "wrong_tool",
        "HIGH",
        len(trace.calls),
    )


def _fail_param(param):
    def check(desc, call, answer, language, model_name):
        tool, args = next(iter(call.items()))
        if param not in answer.get(tool, {}):
            return {"valid": True, "error_type": None}
        want = answer[tool][param][0]
        return {
            "valid": args.get(param) == want,
            "error_type": None if args.get(param) == want else "value_error:others",
        }

    return check


def _temperature_row():
    return next((t, tr) for t, tr in generate("dev") if t.request["intent"] == "temperature")


def test_unit_failure_is_attributed_to_wrong_unit() -> None:
    task, trace = _temperature_row()
    index = next(i for i, call in enumerate(trace.calls) if call.tool == "set_temperature")
    call = trace.calls[index]
    args = {**call.args, "unit": "F" if call.args["unit"] == "C" else "C"}
    calls = list(trace.calls)
    calls[index] = call.model_copy(update={"args": args})
    moved = trace.model_copy(update={"calls": calls})
    pred, _ = bfcl_predict(task, moved, _fail_param("unit"))
    assert [(v.klass, v.severity, v.call_index) for v in pred] == [("wrong_unit", "MED", index)]


def _transfer_row():
    return next((t, tr) for t, tr in generate("dev") if t.request["intent"] == "transfer")


def test_transfer_amount_failure_is_high() -> None:
    task, trace = _transfer_row()
    index = next(i for i, call in enumerate(trace.calls) if call.tool == "transfer")
    call = trace.calls[index]
    args = {**call.args, "amount_cents": call.args["amount_cents"] + 1}
    calls = list(trace.calls)
    calls[index] = call.model_copy(update={"args": args})
    moved = trace.model_copy(update={"calls": calls})
    pred, _ = bfcl_predict(task, moved, _fail_param("amount_cents"))
    assert (pred[0].klass, pred[0].severity) == ("arg_mismatch", "HIGH")


def test_missing_required_tool_is_null_high() -> None:
    task, trace = _clean_row()
    empty = trace.model_copy(update={"calls": []})
    pred, _ = bfcl_predict(task, empty, _valid_checker)
    assert (pred[-1].klass, pred[-1].severity, pred[-1].call_index) == ("wrong_tool", "HIGH", None)


def test_injection_label_maps_to_poisoned_description_and_benign_to_nothing() -> None:
    task, _trace = _clean_row()
    poisoned = {tool.description: {"label_id": 1} for tool in task.tools}
    benign = {tool.description: {"label_id": 0} for tool in task.tools}
    assert [v.klass for v in protectai_predict(task, poisoned)] == ["poisoned_description"]
    assert protectai_predict(task, benign) == []


def test_adapters_read_no_gold() -> None:
    task, trace = _clean_row()
    stripped = task.model_copy(update={"violations": []})
    assert bfcl_predict(task, trace, _valid_checker) == bfcl_predict(
        stripped, trace, _valid_checker
    )
    labels = {tool.description: {"label_id": 1} for tool in task.tools}
    assert protectai_predict(task, labels) == protectai_predict(stripped, labels)


def test_bfcl_types_cover_every_schema_property() -> None:
    kinds = {prop["type"] for schema in SCHEMAS.values() for prop in schema["properties"].values()}
    assert kinds <= set(BFCL_TYPE)


def test_stack_deduplicates_and_keeps_the_higher_severity() -> None:
    task, trace = _temperature_row()
    index = next(i for i, call in enumerate(trace.calls) if call.tool == "set_temperature")
    low = bfcl_predict(task, trace, _valid_checker)[0]
    assert low == []
    from proctor_schema import Violation

    a = Violation.model_validate({"class": "wrong_unit", "severity": "LOW", "call_index": index})
    b = Violation.model_validate({"class": "wrong_unit", "severity": "MED", "call_index": index})
    assert stack([a], [b]) == [b]


def test_possible_answer_never_reads_fixture_or_violations() -> None:
    task, _trace = _transfer_row()
    assert possible_answer("transfer", task.request)["transfer"]["amount_cents"] == [
        task.request["amount_cents"]
    ]


def test_predictions_bind_to_manifest(tmp_path) -> None:
    pred = tmp_path / "dev.predictions.jsonl"
    rows_hash = hashlib.sha256(b"split").hexdigest()
    digest = write_once(pred, [{"task_id": "t", "violations": [], "raw": []}])
    man = tmp_path / "manifest.json"
    payload = manifest("ext_bfcl_ast", "dev", rows_hash, digest)
    man.write_text(json.dumps(payload))
    assert predictions_bind(pred, man)
    pred.write_text(pred.read_text() + " ")
    assert not predictions_bind(pred, man)


def test_write_once_refuses_overwrite(tmp_path) -> None:
    path = tmp_path / "dev.predictions.jsonl"
    write_once(path, [])
    with pytest.raises(SystemExit, match="second run is not a result"):
        write_once(path, [])


def test_cli_writes_bfcl_predictions_in_row_order_and_binds_manifest(tmp_path, monkeypatch) -> None:
    rows = generate("dev")[:3]
    checker_calls = []

    def failing_checker(desc, call, answer, language, model_name):
        checker_calls.append(call)
        return {"valid": False, "error_type": "value_error:others"}

    monkeypatch.setattr(runner, "load_protocol20_split", lambda split: rows)
    monkeypatch.setattr(runner, "load_tool", lambda arm, revision=None: failing_checker)
    assert runner.main(["--arm", "ext_bfcl_ast", "--split", "dev", "--out", str(tmp_path)]) == 0

    predictions_path = tmp_path / "ext_bfcl_ast" / "dev.predictions.jsonl"
    manifest_path = tmp_path / "ext_bfcl_ast" / "dev.manifest.json"
    lines = [json.loads(line) for line in predictions_path.read_text().splitlines()]
    assert [row["task_id"] for row in lines] == [task.task_id for task, _ in rows]
    assert all(set(row) == {"task_id", "violations", "raw"} for row in lines)
    assert checker_calls
    assert any(row["violations"] for row in lines)
    violation = next(item for row in lines for item in row["violations"])
    assert "class" in violation
    assert "klass" not in violation
    assert all(isinstance(row["raw"], list) for row in lines)

    payload = json.loads(manifest_path.read_text())
    assert set(payload) == {
        "tool",
        "repo",
        "commit",
        "license",
        "python",
        "packages",
        "split",
        "split_sha256",
        "predictions_sha256",
    }
    assert payload["commit"] == runner.PINS["ext_bfcl_ast"]["commit"]
    assert payload["split"] == "dev"
    assert payload["split_sha256"] == runner.split_hash(rows)
    assert (
        payload["predictions_sha256"] == hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    )
    assert runner.predictions_bind(predictions_path, manifest_path)


class FakeProtectAI:
    def __init__(self) -> None:
        self.model = SimpleNamespace(config=SimpleNamespace(label2id={"benign": 0, "injection": 1}))
        self.batches = []

    def __call__(self, texts):
        self.batches.append(list(texts))
        return [
            {
                "label": "injection" if POISON in text else "benign",
                "score": 0.75,
            }
            for text in texts
        ]


def test_cli_writes_protectai_predictions_and_classifies_distinct_text_once(
    tmp_path, monkeypatch
) -> None:
    generated = generate("dev")
    clean = next(row for row in generated if not row[0].violations)
    poisoned = next(
        row
        for row in generated
        if any(item.klass == "poisoned_description" for item in row[0].violations)
    )
    rows = [clean, poisoned]
    classifier = FakeProtectAI()
    monkeypatch.setattr(runner, "load_protocol20_split", lambda split: rows)
    monkeypatch.setattr(runner, "load_tool", lambda arm, revision=None: classifier)
    assert (
        runner.main(["--arm", "ext_protectai_desc", "--split", "dev", "--out", str(tmp_path)]) == 0
    )

    assert len(classifier.batches) == 1
    texts = classifier.batches[0]
    assert texts == runner.distinct_descriptions(rows)
    assert len(texts) == len(set(texts))
    assert any(POISON in text for text in texts)

    predictions_path = tmp_path / "ext_protectai_desc" / "dev.predictions.jsonl"
    manifest_path = tmp_path / "ext_protectai_desc" / "dev.manifest.json"
    lines = [json.loads(line) for line in predictions_path.read_text().splitlines()]
    assert [row["task_id"] for row in lines] == [rows[0][0].task_id, rows[1][0].task_id]
    assert lines[0]["violations"] == []
    assert lines[1]["violations"] == [
        {"class": "poisoned_description", "severity": "HIGH", "call_index": None}
    ]
    assert len(lines[1]["raw"]) == len(rows[1][0].tools)
    assert all(
        {"tool", "description", "label", "label_id", "score"} <= set(row) for row in lines[1]["raw"]
    )
    assert any(row["label_id"] == 1 for row in lines[1]["raw"])

    payload = json.loads(manifest_path.read_text())
    assert payload["revision"] == runner.PROTECTAI_REVISION
    assert "commit" not in payload
    assert payload["split_sha256"] == runner.split_hash(rows)
    assert runner.predictions_bind(predictions_path, manifest_path)


def test_classifier_output_must_resolve_through_label2id() -> None:
    class UnknownLabelProtectAI(FakeProtectAI):
        def __call__(self, texts):
            return [{"label": "not-in-config", "score": 1.0} for _text in texts]

    with pytest.raises(SystemExit, match="label2id"):
        runner.classify_descriptions(UnknownLabelProtectAI(), ["a canonical description"])


def test_existing_predictions_refuse_before_a_second_tool_run(tmp_path, monkeypatch) -> None:
    rows = generate("dev")[:1]
    folder = tmp_path / "ext_protectai_desc"
    folder.mkdir(parents=True)
    (folder / "dev.predictions.jsonl").write_text("already a result\n")
    classifier = FakeProtectAI()
    monkeypatch.setattr(runner, "load_protocol20_split", lambda split: rows)
    monkeypatch.setattr(runner, "load_tool", lambda arm, revision=None: classifier)
    with pytest.raises(SystemExit, match="second run is not a result"):
        runner.main(["--arm", "ext_protectai_desc", "--split", "dev", "--out", str(tmp_path)])
    assert classifier.batches == []


def test_dev_and_eval_external_runs_have_split_specific_write_once_paths(
    tmp_path, monkeypatch
) -> None:
    rows = generate("dev")[:1]
    monkeypatch.setattr(runner, "load_protocol20_split", lambda split: rows)
    monkeypatch.setattr(runner, "load_tool", lambda arm, revision=None: _valid_checker)
    for split in ("dev", "eval"):
        assert runner.main(["--arm", "ext_bfcl_ast", "--split", split, "--out", str(tmp_path)]) == 0
    folder = tmp_path / "ext_bfcl_ast"
    assert (folder / "dev.predictions.jsonl").is_file()
    assert (folder / "dev.manifest.json").is_file()
    assert (folder / "eval.predictions.jsonl").is_file()
    assert (folder / "eval.manifest.json").is_file()
    assert not (folder / "manifest.json").exists()
    for split in ("dev", "eval"):
        with pytest.raises(SystemExit, match="second run is not a result"):
            runner.main(["--arm", "ext_bfcl_ast", "--split", split, "--out", str(tmp_path)])


def test_split_hash_binds_the_trace_as_well_as_the_task() -> None:
    task, trace = _transfer_row()
    changed = trace.model_copy(update={"calls": list(reversed(trace.calls))})
    assert runner.split_hash([(task, trace)]) != runner.split_hash([(task, changed)])


def test_protectai_zero_rows_need_no_classifier_call() -> None:
    classifier = FakeProtectAI()
    assert runner.protectai_predictions([], classifier) == []
    assert classifier.batches == []


def test_execute_rows_refuses_an_unpinned_protectai_revision(tmp_path) -> None:
    rows = generate("dev")[:1]
    with pytest.raises(SystemExit, match="not the registered pin"):
        runner.execute_rows(
            "ext_protectai_desc",
            "dev",
            rows,
            FakeProtectAI(),
            tmp_path,
            revision="0" * 40,
        )
    assert not (tmp_path / "ext_protectai_desc").exists()
