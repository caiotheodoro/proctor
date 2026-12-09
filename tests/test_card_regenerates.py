"""The committed card is what the code produces, and the run path cannot demote it."""

import json
from pathlib import Path

import pytest
from proctor_eval import cli
from proctor_eval.score import VERDICT_MEANING

ROOT = Path(__file__).resolve().parents[1]
MODEL_FREE = ("flag_everything", "schema_only", "h1", "h2", "h3", "n", "split", "post_hoc")


@pytest.fixture(scope="module")
def fresh() -> dict:
    return cli.score_baselines()


@pytest.fixture()
def card() -> dict:
    return json.loads((ROOT / "MEASUREMENT_CARD.json").read_text())


def test_model_free_blocks_regenerate_from_code(fresh, card) -> None:
    assert cli.drifted_keys(fresh, card) == []
    for key in MODEL_FREE:
        assert key in fresh, key
    for key in ("flag_everything", "schema_only", "h1", "h2", "h3", "n", "split"):
        assert fresh[key] == card["results"][key], key


def test_post_hoc_block_in_the_card_is_current(fresh, card) -> None:
    rebuilt = cli.attach_model_equivalence({**card["results"], "post_hoc": fresh["post_hoc"]})
    assert rebuilt["post_hoc"] == card["results"]["post_hoc"]
    assert card["verdict_meaning"] == VERDICT_MEANING


def test_drift_is_named(fresh, card) -> None:
    moved = json.loads(json.dumps(card))
    moved["results"]["schema_only"]["enforce"]["mean"] += 1
    del moved["results"]["post_hoc"]["arms"]["flag_nothing"]
    drift = cli.drifted_keys(fresh, moved)
    assert "schema_only.enforce.mean" in drift
    assert "post_hoc.arms.flag_nothing.enforce.total" in drift


def test_drift_report_carries_both_values(fresh, card) -> None:
    moved = json.loads(json.dumps(card))
    committed = moved["results"]["h1"]["lo"]
    moved["results"]["h1"]["lo"] = committed + 0.000001
    del moved["results"]["n"]
    report = cli.drift_report(fresh, moved)
    assert report == {"h1.lo": (committed + 0.000001, committed), "n": (cli.ABSENT, 252)}


def test_one_unit_in_the_last_rounded_place_is_drift(fresh, card) -> None:
    # No tolerance: the sixth decimal is the precision the card publishes, so a change there
    # is a changed card. docs/REPRODUCTION.md says why platform noise cannot produce one.
    for key, value in cli._flatten(fresh).items():
        if not isinstance(value, float):
            continue
        moved = json.loads(json.dumps(card))
        node = moved["results"]
        *parents, leaf = key.split(".")
        for part in parents:
            node = node[part]
        node[leaf] = round(value + 0.000001, 6)
        assert cli.drifted_keys(fresh, moved) == [key], key


def test_the_inputs_to_every_rounded_figure_are_integers() -> None:
    # The stability argument for exact comparison rests on this: a per-task loss is a sum of
    # products of the weights in CONTRACTS.md section 3 and 7, all integers, so sums of them
    # are exact in a double and each published mean is a single correctly rounded division.
    from proctor_eval.posthoc import flag_nothing
    from proctor_eval.score import flag_everything, task_loss
    from proctor_forge.generate import generate
    from proctor_schema_check import schema_only

    arms = (flag_nothing, flag_everything, schema_only)
    for task, trace in generate("test"):
        for arm in arms:
            for profile in ("enforce", "audit"):
                loss = task_loss(task.violations, arm(task, trace), profile)
                assert loss == int(loss) and abs(loss) < 2**53, (task.task_id, profile)


def test_a_drifted_key_is_printed_with_both_values(monkeypatch, tmp_path, capsys) -> None:
    moved = json.loads((ROOT / "MEASUREMENT_CARD.json").read_text())
    committed = moved["results"]["schema_only"]["audit"]["mean"]
    moved["results"]["schema_only"]["audit"]["mean"] = 99.5
    _point_at(monkeypatch, tmp_path, json.dumps(moved, indent=2, sort_keys=True) + "\n")
    with pytest.raises(SystemExit, match="1 model-free keys drifted"):
        cli.baselines()
    err = capsys.readouterr().err
    key = "results.schema_only.audit.mean"
    assert f"{key} differs from the committed card: committed 99.5, recomputed {committed!r}" in err


def _point_at(monkeypatch, tmp_path, card_text: str | None) -> Path:
    target = tmp_path / "MEASUREMENT_CARD.json"
    if card_text is not None:
        target.write_text(card_text)
    monkeypatch.setattr(cli, "CARD", target)
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(cli, "write_card", lambda payload: _write(target, payload))
    return target


def _write(target: Path, payload: dict) -> Path:
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return target


def test_baselines_without_model_artifacts_leaves_the_card_alone(
    monkeypatch, tmp_path, capsys
) -> None:
    text = (ROOT / "MEASUREMENT_CARD.json").read_text()
    target = _point_at(monkeypatch, tmp_path, text)
    cli.baselines()
    assert target.read_text() == text
    assert "card left untouched" in capsys.readouterr().out


def test_baselines_exits_non_zero_when_a_model_free_key_drifted(monkeypatch, tmp_path) -> None:
    moved = json.loads((ROOT / "MEASUREMENT_CARD.json").read_text())
    moved["results"]["h1"]["diff"] = -1.0
    text = json.dumps(moved, indent=2, sort_keys=True) + "\n"
    target = _point_at(monkeypatch, tmp_path, text)
    with pytest.raises(SystemExit, match="drifted"):
        cli.baselines()
    assert target.read_text() == text


def test_card_refuses_to_drop_a_model_arm_block(monkeypatch, tmp_path) -> None:
    text = (ROOT / "MEASUREMENT_CARD.json").read_text()
    target = _point_at(monkeypatch, tmp_path, text)
    with pytest.raises(SystemExit, match="nothing was written"):
        cli.emit_card()
    assert target.read_text() == text


def test_baselines_never_writes_a_card_when_none_exists(monkeypatch, tmp_path) -> None:
    target = _point_at(monkeypatch, tmp_path, None)
    with pytest.raises(SystemExit, match="`make card` is the only writer"):
        cli.baselines()
    assert not target.exists()


def test_card_writes_a_not_verified_card_when_none_exists(monkeypatch, tmp_path) -> None:
    target = _point_at(monkeypatch, tmp_path, None)
    cli.emit_card(cli.score_baselines())
    written = json.loads(target.read_text())
    assert written["verdict"] == "NOT_VERIFIED"
    assert len(written["unmet"]) == 2
    assert "h4" not in written["results"] and "judge" not in written["results"]
    assert "model_arms_vs_flag_nothing" not in written["results"]["post_hoc"]


def test_card_refuses_model_free_drift(monkeypatch, tmp_path) -> None:
    moved = json.loads((ROOT / "MEASUREMENT_CARD.json").read_text())
    moved["results"]["h1"]["diff"] = -1.0
    text = json.dumps(moved, indent=2, sort_keys=True) + "\n"
    target = _point_at(monkeypatch, tmp_path, text)
    with pytest.raises(SystemExit, match="model-free keys differ"):
        cli.emit_card(cli.score_baselines())
    assert target.read_text() == text


def test_posthoc_touches_only_its_two_keys(monkeypatch, tmp_path) -> None:
    before = json.loads((ROOT / "MEASUREMENT_CARD.json").read_text())
    stripped = json.loads(json.dumps(before))
    del stripped["results"]["post_hoc"]
    del stripped["verdict_meaning"]
    target = _point_at(monkeypatch, tmp_path, json.dumps(stripped, indent=2, sort_keys=True))
    cli.posthoc()
    after = json.loads(target.read_text())
    assert after == before
    assert target.read_text() == (ROOT / "MEASUREMENT_CARD.json").read_text()
