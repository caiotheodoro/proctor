"""Pure external-checker adapters. No BFCL, torch, transformers, network, or gold access."""

import hashlib
import json

import pytest
from proctor_eval.external_checkers import (
    BFCL_TYPE,
    bfcl_predict,
    possible_answer,
    protectai_predict,
    stack,
)
from proctor_forge.generate import generate
from proctor_schema import SCHEMAS, Call, Trace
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
