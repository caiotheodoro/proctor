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


def test_baselines_writes_a_not_verified_card_when_none_exists(monkeypatch, tmp_path) -> None:
    target = _point_at(monkeypatch, tmp_path, None)
    cli.baselines()
    written = json.loads(target.read_text())
    assert written["verdict"] == "NOT_VERIFIED"
    assert len(written["unmet"]) == 2
    assert "h4" not in written["results"] and "judge" not in written["results"]
    assert "model_arms_vs_flag_nothing" not in written["results"]["post_hoc"]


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
