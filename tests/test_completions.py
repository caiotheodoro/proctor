"""A model-arm number reaches the card only when it recomputes from saved raw completions."""

import json
from pathlib import Path

import pytest
from proctor_eval import cli
from proctor_forge import generate
from proctor_judge import StubTransport
from proctor_judge import cli as judge_cli
from proctor_judge.completions import (
    mean,
    read_completions,
    rescore,
    score_completions,
    sha256_of,
    write_row,
)
from proctor_model import train as train_mod
from proctor_schema import JUDGE_MODEL, MODEL_SEEDS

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
        # `_qlora_grpo` adds the revision after the decode; `manifest_for` alone does not.
        manifest["model_revision"] = train_mod.MODEL_REVISION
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


def _rewrite(folder: Path, change) -> dict:
    """Apply `change` to a seed's manifest in place and return the manifest as it was."""
    path = folder / "manifest.json"
    original = json.loads(path.read_text())
    edited = dict(original)
    change(edited)
    path.write_text(json.dumps(edited))
    return original


WRONG_SEEDS = [12345, 22, 999, 11.0, "11", True, None]
WRONG_MODELS = ["not-a-model", "Qwen/Qwen2.5-0.5B-Instruct", JUDGE_MODEL.lower(), "", None]
WRONG_REVISIONS = ["0" * 40, train_mod.MODEL_REVISION[:39], "main", "", None]


@pytest.mark.parametrize(
    ("key", "values"),
    [("model_seed", WRONG_SEEDS), ("model", WRONG_MODELS), ("model_revision", WRONG_REVISIONS)],
)
def test_a_manifest_for_another_seed_model_or_revision_is_refused(tmp_path, key, values) -> None:
    """The hash and the loss still recompute in every case. Only the one name is wrong."""
    _backed_artifacts(tmp_path)
    folder = tmp_path / "train" / "seed-11"
    path = folder / "manifest.json"
    good = path.read_text()
    assert cli.trained_losses(tmp_path) is not None
    for value in values:
        _rewrite(folder, lambda item, value=value: item.__setitem__(key, value))
        assert cli.trained_losses(tmp_path) is None, (key, value)
    _rewrite(folder, lambda item: item.pop(key))
    assert cli.trained_losses(tmp_path) is None, f"{key} absent"
    path.write_text(good)
    assert cli.trained_losses(tmp_path) is not None


def test_every_seed_is_bound_not_only_the_first(tmp_path) -> None:
    _backed_artifacts(tmp_path)
    for seed in MODEL_SEEDS:
        folder = tmp_path / "train" / f"seed-{seed}"
        for key in ("model_seed", "model", "model_revision"):
            good = _rewrite(folder, lambda item, key=key: item.pop(key))
            assert cli.trained_losses(tmp_path) is None, (seed, key)
            (folder / "manifest.json").write_text(json.dumps(good))
    assert cli.trained_losses(tmp_path) is not None


def test_one_seed_copied_into_four_folders_is_refused(tmp_path, baseline) -> None:
    """Verifier problem 1: a real folder copied three times gave four seeds with SD 0."""
    _backed_artifacts(tmp_path)
    source = tmp_path / "train" / "seed-11"
    for seed in (22, 33, 44):
        folder = tmp_path / "train" / f"seed-{seed}"
        for name in ("manifest.json", "test.completions.jsonl"):
            (folder / name).write_bytes((source / name).read_bytes())
    assert cli.trained_runs(tmp_path) is None
    assert "h4" not in cli.attach_trained(baseline, tmp_path)
    assert any("trained arm" in line for line in cli.unmet_claims(tmp_path))


def _gold_completions_with_their_own_hash(artifacts: Path) -> dict[int, dict]:
    """The closure forgery: gold labels saved as completions, hash and loss computed from them.

    No model is called. The file is in split order, the hash is the file's hash and the loss
    is the loss the file scores, so the completions check alone accepts every folder.
    """
    rows = generate("test")
    manifests = {}
    for seed in MODEL_SEEDS:
        folder = artifacts / "train" / f"seed-{seed}"
        folder.mkdir(parents=True)
        sink = folder / "test.completions.jsonl"
        raws = []
        with sink.open("w") as handle:
            for task, _ in rows:
                dumped = [item.model_dump(mode="json", by_alias=True) for item in task.violations]
                raws.append(json.dumps({"violations": dumped}))
                write_row(handle, task.task_id, raws[-1])
        manifests[seed] = {
            "backend": "qlora-grpo",
            "completions_sha256": sha256_of(sink),
            "data_seed_excluded": 999,
            "test_enforce_loss": mean(score_completions(rows, raws)["losses"]["enforce"]),
        }
    return manifests


def _write_manifests(artifacts: Path, manifests: dict[int, dict]) -> None:
    for seed, manifest in manifests.items():
        path = artifacts / "train" / f"seed-{seed}" / "manifest.json"
        path.write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    "names",
    [
        {},
        {"model_seed": 12345, "model": "not-a-model"},
        {"model_seed": 12345, "model": "not-a-model", "model_revision": "0" * 40},
    ],
)
def test_a_self_computed_hash_alone_is_not_enough(tmp_path, baseline, names) -> None:
    """Closure item 1, as run: `model_seed: 12345`, `model: "not-a-model"`, no revision."""
    manifests = _gold_completions_with_their_own_hash(tmp_path)
    _write_manifests(tmp_path, {seed: {**item, **names} for seed, item in manifests.items()})
    rows = generate("test")
    for seed, item in manifests.items():
        sink = tmp_path / "train" / f"seed-{seed}" / "test.completions.jsonl"
        # The part that was the whole gate still passes: the hash is real and so is the loss.
        scored = rescore(sink, rows, item["completions_sha256"])
        assert scored is not None
        assert mean(scored["losses"]["enforce"]) == item["test_enforce_loss"] == 0.0
    assert cli.trained_runs(tmp_path) is None
    scored = cli.attach_trained(baseline, tmp_path)
    assert "h4" not in scored and "trained_enforce" not in scored["published"]
    assert any("trained arm" in line for line in cli.unmet_claims(tmp_path))


def test_what_the_binding_does_not_stop(tmp_path, baseline) -> None:
    """The limit, held as a test so no document can say the seam is closed.

    A script that also copies three public constants into each manifest is accepted, with
    `h4.holds` true and no model anywhere. The names are self-attested, as the hash is.
    docs/RED-TEAM.md A19 says what would close it; nothing in this repository can.
    """
    manifests = _gold_completions_with_their_own_hash(tmp_path)
    _write_manifests(
        tmp_path,
        {
            seed: {
                **item,
                "model": JUDGE_MODEL,
                "model_revision": train_mod.MODEL_REVISION,
                "model_seed": seed,
            }
            for seed, item in manifests.items()
        },
    )
    scored = cli.attach_trained(baseline, tmp_path)
    assert scored["h4"]["losses"] == [0.0, 0.0, 0.0, 0.0]
    assert scored["h4"]["holds"] is True
