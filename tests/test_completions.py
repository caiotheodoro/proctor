"""A model-arm number reaches the card only when it recomputes from saved raw completions."""

import json
from pathlib import Path

import pytest
from proctor_eval import cli
from proctor_forge import generate
from proctor_judge import StubTransport
from proctor_judge import cli as judge_cli
from proctor_judge.completions import read_completions, rescore, sha256_of, write_row
from proctor_model import train as train_mod

ROOT = Path(__file__).resolve().parents[1]
GOOD = '{"violations":[{"class":"schema_break","severity":"LOW","call_index":1}]}'
EMPTY = '{"violations":[]}'
SKELETON = '```json\n{"violations":[{"class":"<id>","severity":"<LOW|MED|HIGH>"}]}\n```'
SEED_TEXTS = {11: GOOD, 22: EMPTY, 33: SKELETON, 44: "no"}


def test_judge_completions_are_saved_and_the_score_recomputes(tmp_path) -> None:
    sink = tmp_path / "dev.completions.jsonl"
    payload = judge_cli.run("dev", transport=StubTransport(GOOD), sink=sink)
    lines = [json.loads(line) for line in sink.read_text().splitlines()]
    assert len(lines) == payload["n"] == 84
    assert {line["completion"] for line in lines} == {GOOD}
    assert payload["parse_misses"] == 0 and payload["parsed_nonempty"] == 84
    again = judge_cli.payload_from(rescore(sink, generate("dev"), payload["completions_sha256"]))
    assert all(payload[key] == value for key, value in again.items())


def test_a_fenced_skeleton_is_kept_verbatim_and_counted_as_a_miss(tmp_path) -> None:
    sink = tmp_path / "dev.completions.jsonl"
    payload = judge_cli.run("dev", transport=StubTransport(SKELETON), sink=sink)
    assert payload["parse_misses"] == 84 and payload["parsed_nonempty"] == 0
    assert json.loads(sink.read_text().splitlines()[0])["completion"] == SKELETON
    empty = judge_cli.run("dev", transport=StubTransport(EMPTY), sink=tmp_path / "e.jsonl")
    # The same loss as a parsed empty list. Only the saved text and the count tell them apart.
    assert payload["losses"] == empty["losses"]
    assert empty["parse_misses"] == 0 and empty["parsed_nonempty"] == 0


def test_a_completions_file_for_another_split_or_order_is_refused(tmp_path) -> None:
    rows = generate("dev")
    sink = tmp_path / "dev.completions.jsonl"
    with sink.open("w") as handle:
        for task, _ in rows:
            write_row(handle, task.task_id, EMPTY)
    assert rescore(sink, rows, sha256_of(sink)) is not None
    assert rescore(sink, rows, "0" * 64) is None
    assert rescore(sink, rows, None) is None
    assert rescore(sink, generate("test"), sha256_of(sink)) is None
    with pytest.raises(ValueError, match="in split order"):
        read_completions(sink, list(reversed(rows)))
    lines = sink.read_text().splitlines()
    sink.write_text("\n".join(lines[:-1]) + "\n")
    assert rescore(sink, rows, sha256_of(sink)) is None
    sink.write_text("\n".join([*lines[:-1], json.dumps({"task_id": rows[-1][0].task_id})]) + "\n")
    assert rescore(sink, rows, sha256_of(sink)) is None
    sink.write_text("not json\n")
    assert rescore(sink, rows, sha256_of(sink)) is None


def _typed_artifacts(artifacts: Path) -> None:
    """Five files typed by hand from the card, with no completions: the forgery."""
    card = json.loads((ROOT / "MEASUREMENT_CARD.json").read_text())["results"]
    judge = artifacts / "judge" / "test.json"
    judge.parent.mkdir(parents=True)
    block = card["judge"]
    payload = {
        "losses": {"audit": block["audit"], "enforce": block["enforce"]},
        "model": block["model"],
        "n": block["n"],
        "override": False,
        "parse_misses": block["parse_misses"],
        "split": "test",
    }
    judge.write_text(json.dumps(payload))
    for seed in (11, 22, 33, 44):
        manifest = train_mod.manifest_for(seed, "qlora-grpo", 420)
        manifest["test_enforce_loss"] = 0.5
        path = artifacts / "train" / f"seed-{seed}" / "manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(manifest))


def _backed_artifacts(artifacts: Path) -> None:
    """Stub completions on disk, with payloads computed from them by the repo's own code."""
    rows = generate("test")
    sink = artifacts / "judge" / "test.completions.jsonl"
    payload = judge_cli.run("test", transport=StubTransport(SKELETON), sink=sink)
    (artifacts / "judge" / "test.json").write_text(json.dumps(payload))
    for seed, text in SEED_TEXTS.items():
        folder = artifacts / "train" / f"seed-{seed}"
        folder.mkdir(parents=True)
        with (folder / "test.completions.jsonl").open("w") as handle:
            for task, _ in rows:
                write_row(handle, task.task_id, text)
        manifest = train_mod.manifest_for(seed, "qlora-grpo", 420)
        manifest.update(train_mod.scored_manifest(rows, folder / "test.completions.jsonl", "test"))
        (folder / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture(scope="module")
def baseline() -> dict:
    return cli.score_baselines()


def test_typed_files_without_completions_are_refused(tmp_path, baseline) -> None:
    _typed_artifacts(tmp_path)
    assert cli.trained_losses(tmp_path) is None
    assert cli.judge_payload(tmp_path) is None
    assert len(cli.unmet_claims(tmp_path)) == 2
    scored = cli.attach_judge(cli.attach_trained(baseline, tmp_path), tmp_path)
    assert "h4" not in scored and "judge" not in scored
    assert "trained_enforce" not in scored["published"]


def test_make_card_exits_non_zero_on_typed_files(tmp_path, monkeypatch, baseline) -> None:
    text = (ROOT / "MEASUREMENT_CARD.json").read_text()
    target = tmp_path / "MEASUREMENT_CARD.json"
    target.write_text(text)
    artifacts = tmp_path / "artifacts"
    _typed_artifacts(artifacts)
    (artifacts / "baselines.json").write_text(json.dumps(baseline))
    monkeypatch.setattr(cli, "CARD", target)
    monkeypatch.setattr(cli, "ARTIFACTS", artifacts)
    with pytest.raises(SystemExit, match="nothing was written"):
        cli.main(["card"])
    assert target.read_text() == text


def test_backed_artifacts_reach_the_card_with_their_parse_counts(tmp_path, baseline) -> None:
    _backed_artifacts(tmp_path)
    assert cli.unmet_claims(tmp_path) == []
    scored = cli.attach_judge(cli.attach_trained(baseline, tmp_path), tmp_path)
    assert scored["judge"]["parse_misses"] == 252
    assert scored["h4"]["parse_misses"] == [0, 0, 252, 252]
    assert scored["h4"]["parsed_nonempty"] == [252, 0, 0, 0]
    nothing = baseline["post_hoc"]["arms"]["flag_nothing"]["enforce"]["mean"]
    # Three ways to score the empty prediction, told apart by the counts and the saved text.
    assert scored["h4"]["losses"][1:] == [nothing, nothing, nothing]
    assert scored["h4"]["losses"][0] != nothing
    assert scored["judge"]["enforce"]["mean"] == nothing


@pytest.mark.parametrize("seed", [11, 44])
def test_an_edited_completion_or_an_edited_loss_is_refused(tmp_path, seed) -> None:
    _backed_artifacts(tmp_path)
    folder = tmp_path / "train" / f"seed-{seed}"
    sink = folder / "test.completions.jsonl"
    manifest = json.loads((folder / "manifest.json").read_text())
    original = sink.read_text()

    sink.write_text(original.replace(json.dumps(SEED_TEXTS[seed]), json.dumps(EMPTY), 1))
    assert cli.trained_losses(tmp_path) is None
    sink.write_text(original)
    assert cli.trained_losses(tmp_path) is not None

    moved = {**manifest, "test_enforce_loss": manifest["test_enforce_loss"] - 1.0}
    (folder / "manifest.json").write_text(json.dumps(moved))
    assert cli.trained_losses(tmp_path) is None
    (folder / "manifest.json").write_text(json.dumps({**manifest, "backend": "cpu-smoke"}))
    assert cli.trained_losses(tmp_path) is None


def test_an_edited_judge_payload_is_refused(tmp_path) -> None:
    _backed_artifacts(tmp_path)
    path = tmp_path / "judge" / "test.json"
    payload = json.loads(path.read_text())
    assert cli.judge_payload(tmp_path) == payload
    for key, value in (("parse_misses", 0), ("n", 251), ("override", True), ("split", "dev")):
        path.write_text(json.dumps({**payload, key: value}))
        assert cli.judge_payload(tmp_path) is None, key
    losses = json.loads(json.dumps(payload["losses"]))
    losses["enforce"]["mean"] -= 1.0
    path.write_text(json.dumps({**payload, "losses": losses}))
    assert cli.judge_payload(tmp_path) is None
