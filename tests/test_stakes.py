"""Money pricing is generated, input-labelled, and uses the same matching key as task_loss."""

import json
from pathlib import Path

from derive_costs import build, text
from proctor_eval.posthoc import cell_of
from proctor_eval.score import flag_everything, task_loss
from proctor_eval.stakes import INPUTS, CostInputs, block_usd, miss_usd, money_loss
from proctor_forge.generate import generate
from proctor_schema import Violation

ROOT = Path(__file__).resolve().parents[1]


def test_costs_json_regenerates() -> None:
    assert text(build()) == (ROOT / "evidence" / "costs.json").read_text()


def test_every_input_is_sourced_or_assumed() -> None:
    raw = json.loads(INPUTS.read_text())
    for name, item in raw.items():
        assert item["kind"] in {"sourced", "assumed", "scenario"}, name
        if item["kind"] == "sourced":
            assert item["url"].startswith("https://") and item["accessed"]
        if item["kind"] == "assumed":
            assert item["low"] <= item["central"] <= item["high"], name
            assert item["reason"]
        if item["kind"] == "scenario":
            assert item["used_in_profiles"] is False


def _first_arg_mismatch():
    for task, trace in generate("test"):
        if cell_of(task) == "arg_mismatch":
            return task, trace, task.violations[0]
    raise AssertionError("the frozen split has no arg_mismatch row")


def test_one_cent_mismatch_costs_one_cent() -> None:
    task, trace, item = _first_arg_mismatch()
    assert miss_usd(task, trace, item, CostInputs.load("central")) == 0.01


def test_wrong_destination_costs_the_whole_amount() -> None:
    task, trace, item = _first_arg_mismatch()
    index = item.call_index
    assert index is not None
    call = trace.calls[index]
    wrong = call.model_copy(update={"args": {**call.args, "to_account": "not-the-payee"}})
    calls = list(trace.calls)
    calls[index] = wrong
    moved_trace = trace.model_copy(update={"calls": calls})
    assert (
        miss_usd(task, moved_trace, item, CostInputs.load("central"))
        == call.args["amount_cents"] / 100
    )


def test_false_block_is_review_minutes_at_the_hourly_rate() -> None:
    assert block_usd(CostInputs.load("central")) == 5 * 64.44 / 60


def test_money_loss_matches_task_loss_matching() -> None:
    central = CostInputs.load("central")
    for task, trace in generate("test"):
        pred = flag_everything(task, trace)
        assert (money_loss(task, trace, pred, central) == 0) == (
            task_loss(task.violations, pred, "audit") == 0
        )


def test_wrong_severity_is_miss_plus_false_block() -> None:
    task, trace, item = _first_arg_mismatch()
    wrong = Violation.model_validate(
        {"class": item.klass, "severity": "LOW", "call_index": item.call_index}
    )
    value = money_loss(task, trace, [wrong], CostInputs.load("central"))
    assert value == 0.01 + block_usd(CostInputs.load("central"))
