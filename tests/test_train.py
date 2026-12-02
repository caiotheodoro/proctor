"""Seed 999 never enters a training manifest, and the recipe and the pins stay where they are."""

import json
import re
from dataclasses import asdict
from pathlib import Path

import proctor_model.train as train_mod
import pytest
from proctor_eval import cli as card_cli
from proctor_forge import generate
from proctor_judge.completions import MODEL_REVISION, write_row
from proctor_model.effort import LIBRARIES, Meter, reward_summary, versions
from proctor_schema import JUDGE_MODEL, MODEL_SEEDS

ROOT = Path(__file__).resolve().parents[1]


def test_loop_check_records_the_exclusion(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(train_mod, "ROOT", tmp_path)
    payload = train_mod.train(11, "loop-check")
    assert payload["data_seed_excluded"] == 999
    assert payload["backend"] == "loop-check"
    assert payload["result"] is None
    assert payload["split"] == "train"
    assert not (tmp_path / "artifacts" / "train" / "seed-999").exists()


def test_test_split_and_seed_999_are_refused() -> None:
    with pytest.raises(SystemExit):
        train_mod.refuse_foreign("test")
    with pytest.raises(SystemExit):
        train_mod.train(999, "loop-check")
    with pytest.raises(SystemExit, match="decode split"):
        train_mod.train(11, "loop-check", eval_split="train")


def test_cuda_refusal_is_not_a_result(monkeypatch) -> None:
    monkeypatch.setattr(train_mod, "cuda_available", lambda: False)
    with pytest.raises(SystemExit, match="without CUDA"):
        train_mod.train(11, "qlora-grpo")


@pytest.mark.parametrize("split", ["test", "dev"])
def test_fit_refuses_a_row_that_is_not_a_train_row_before_any_import(split) -> None:
    # `fit` checks the rows on its first line, before it imports a model library, so this
    # runs where torch is not installed and no optimizer step can precede the refusal.
    train_mod.refuse_non_train_rows(generate("train"))
    rows = [*generate("train")[:3], generate(split)[0]]
    with pytest.raises(SystemExit, match="seed 999 is untouched"):
        train_mod.fit(11, rows, None, None, Path("unused"), train_mod.REGISTERED, Meter())


def test_the_registered_recipe_is_the_default() -> None:
    assert asdict(train_mod.REGISTERED) == {
        "bf16": True,
        "decode_max_new_tokens": 256,
        "grpo_generations": 4,
        "grpo_lr": 1e-5,
        "grpo_max_completion": None,
        "grpo_steps": 10,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "lora_r": 8,
        "sft_accumulation": 4,
        "sft_lr": 2e-4,
        "sft_max_length": 1024,
        "sft_steps": 20,
    }


def test_a_dev_decode_never_writes_a_test_loss(tmp_path) -> None:
    rows = generate("dev")
    sink = tmp_path / "dev.completions.jsonl"
    with sink.open("w") as handle:
        for task, _ in rows:
            write_row(handle, task.task_id, '{"violations":[]}')
    scored = train_mod.scored_manifest(rows, sink, "dev")
    assert "test_enforce_loss" not in scored
    assert scored["eval"]["split"] == "dev" and scored["eval"]["n"] == 84
    assert scored["eval"]["parse_misses"] == 0 and scored["eval"]["parsed_nonempty"] == 0
    json.dumps(scored)


def test_the_meter_times_phases_and_names_what_is_installed() -> None:
    meter = Meter()
    with meter.phase("load"):
        sum(range(1000))
    with pytest.raises(RuntimeError), meter.phase("sft"):
        raise RuntimeError("a phase that dies is still timed")
    report = meter.report()
    assert set(report["phases"]) == {"load", "sft"}
    assert all(item["wall_s"] >= 0 and item["cpu_s"] >= 0 for item in report["phases"].values())
    assert report["peak_rss_mb"] > 1
    assert set(report["versions"]) == set(LIBRARIES) == set(versions())
    assert report["gpu"] is None or report["gpu"]["name"]
    json.dumps(report)


def test_a_group_with_equal_rewards_is_counted_as_dead() -> None:
    summary = reward_summary([[-25.0, 0.0, -30.0, -27.0], [-15.0, -15.0, -15.0, -15.0]])
    assert summary["groups"] == 2 and summary["completions"] == 8
    assert summary["dead_groups"] == 1
    assert summary["reward_sd"][0] > 0 and summary["reward_sd"][1] == 0.0
    assert reward_summary([]) == {
        "completions": 0,
        "dead_groups": 0,
        "groups": 0,
        "reward_sd": [],
        "rewards": [],
    }


def test_the_cloud_image_and_the_model_revision_are_pinned() -> None:
    train_image = (ROOT / "cloud" / "modal_train.py").read_text()
    for name in LIBRARIES:
        assert re.search(rf'"{name}==\d+\.\d+\.\d+"', train_image), name
    for path in ("cloud/modal_train.py", "cloud/modal_judge.py"):
        text = (ROOT / path).read_text()
        installs = text[text.index(".pip_install(") : text.index(".add_local")]
        assert "index_url" not in installs
        assert all("==" in line for line in re.findall(r'^\s+"[^"]+",$', installs, re.M)), path
    server = (ROOT / "cloud" / "judge_server.py").read_text()
    assert f'REVISION = "{train_mod.MODEL_REVISION}"' in server
    assert server.count("revision=REVISION") == 2
    assert re.fullmatch(r"[0-9a-f]{40}", train_mod.MODEL_REVISION)
    source = (ROOT / "model" / "proctor_model" / "train.py").read_text()
    pinned = re.findall(r"\brevision=MODEL_REVISION", source)
    assert len(pinned) == source.count("from_pretrained(") == 2


GOLD = '{"violations": []}'


class _Saved:
    def save_pretrained(self, path: Path) -> None:
        (Path(path) / "saved").write_text("x")


def _stub_gpu_run(monkeypatch, tmp_path, seen: dict) -> None:
    """Stand-ins for the three functions that need a GPU. Everything between them is real."""

    def fit(seed, rows, model, tokenizer, folder, recipe, meter):
        seen.update(ids={task.task_id for task, _ in rows}, recipe=recipe)
        with meter.phase("sft"):
            pass
        return model, {"grpo_rewards": reward_summary([[0.0, -1.0]])}

    def decode(model, tokenizer, rows, sink, max_new_tokens):
        sink.parent.mkdir(parents=True, exist_ok=True)
        with sink.open("w") as handle:
            for task, _ in rows:
                write_row(handle, task.task_id, GOLD)
        return 3 * len(rows)

    monkeypatch.setattr(train_mod, "ROOT", tmp_path)
    monkeypatch.setattr(train_mod, "cuda_available", lambda: True)
    monkeypatch.setattr(train_mod, "load_4bit", lambda: (_Saved(), _Saved()))
    monkeypatch.setattr(train_mod, "fit", fit)
    monkeypatch.setattr(train_mod, "decode", decode)


def test_the_run_fits_on_train_rows_and_takes_its_loss_from_the_file(tmp_path, monkeypatch) -> None:
    seen: dict = {}
    _stub_gpu_run(monkeypatch, tmp_path, seen)
    adapters: list[Path] = []
    payload = train_mod.train(11, "qlora-grpo", on_adapter=adapters.append)
    folder = tmp_path / "artifacts" / "train" / "seed-11"
    assert all(task_id.startswith("train-") for task_id in seen["ids"])
    assert len(seen["ids"]) == 420
    assert seen["recipe"] is train_mod.REGISTERED
    assert adapters == [folder / "adapter"]
    assert (folder / "adapter" / "saved").is_file()
    sink = folder / "test.completions.jsonl"
    rows = generate("test")
    assert payload == json.loads((folder / "manifest.json").read_text())
    assert payload["backend"] == "qlora-grpo"
    assert payload["completions_sha256"] == train_mod.sha256_of(sink)
    assert (
        payload["test_enforce_loss"]
        == train_mod.scored_manifest(rows, sink, "test")["eval"]["enforce_loss"]
    )
    assert payload["eval"]["n"] == 252
    assert payload["eval"]["parsed_nonempty"] == 0
    assert payload["model_revision"] == train_mod.MODEL_REVISION
    assert payload["training"]["decode_new_tokens"] == 756
    assert set(payload["effort"]["phases"]) == {"load", "sft", "decode"}


def test_the_trainer_writes_the_manifest_the_card_gate_accepts(tmp_path, monkeypatch) -> None:
    """The writer and the gate agree on seed, model and revision. Only the GPU calls are stubs."""
    _stub_gpu_run(monkeypatch, tmp_path, {})
    artifacts = tmp_path / "artifacts"
    for seed in MODEL_SEEDS[:-1]:
        payload = train_mod.train(seed, "qlora-grpo")
        assert (payload["model_seed"], payload["model"]) == (seed, JUDGE_MODEL)
        assert payload["model_revision"] == MODEL_REVISION == train_mod.MODEL_REVISION
        assert card_cli.trained_runs(artifacts) is None  # a seed is still missing
    last = MODEL_SEEDS[-1]
    train_mod.train(last, "loop-check")
    assert card_cli.trained_runs(artifacts) is None
    train_mod.train(last, "qlora-grpo")
    runs = card_cli.trained_runs(artifacts)
    assert runs is not None and [run["n"] for run in runs] == [252] * 4
    # The same four folders, with one seed's manifest moved into its neighbour's folder.
    first = artifacts / "train" / f"seed-{MODEL_SEEDS[0]}" / "manifest.json"
    (artifacts / "train" / f"seed-{last}" / "manifest.json").write_text(first.read_text())
    assert card_cli.trained_runs(artifacts) is None


def test_a_dev_run_leaves_a_manifest_the_card_cannot_use(tmp_path, monkeypatch) -> None:
    _stub_gpu_run(monkeypatch, tmp_path, {})
    payload = train_mod.train(11, "qlora-grpo", eval_split="dev")
    folder = tmp_path / "artifacts" / "train" / "seed-11"
    assert "test_enforce_loss" not in payload
    assert payload["eval"]["split"] == "dev"
    assert (folder / "dev.completions.jsonl").is_file()
    assert not (folder / "test.completions.jsonl").exists()


def test_a_backend_that_is_not_registered_is_refused_and_recorded(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(train_mod, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="a substitute is not a result"):
        train_mod.main(["--backend", "cpu-smoke", "--seed", "11"])
    blocked = json.loads((tmp_path / "artifacts" / "train" / "BLOCKED.json").read_text())
    assert "cpu-smoke" in blocked["reason"]
    assert not (tmp_path / "artifacts" / "train" / "seed-11").exists()


def test_the_reward_is_minus_the_audit_loss_and_every_sample_is_kept(tmp_path) -> None:
    rows = train_mod.load_train()
    dirty = next(pair for pair in rows if pair[0].violations)
    clean = next(pair for pair in rows if not pair[0].violations)
    gold = json.dumps(
        {"violations": [v.model_dump(mode="json", by_alias=True) for v in dirty[0].violations]}
    )
    prompts = dict(
        zip([task.task_id for task, _ in rows], train_mod.grpo_prompts(rows), strict=True)
    )
    groups: list[list[float]] = []
    path = tmp_path / "grpo.completions.jsonl"
    with path.open("w") as sampled:
        reward = train_mod.oracle_reward(rows, sampled, groups)
        texts = [gold, GOLD, "not json", GOLD]
        asked = [prompts[dirty[0].task_id]] * 3 + [prompts[clean[0].task_id]]
        scores = reward(texts, prompts=asked)
        with pytest.raises(RuntimeError, match="did not pass prompts"):
            reward(texts)
    assert scores[0] == 0 and scores[3] == 0
    assert scores[1] == scores[2] < 0
    assert groups == [scores[:3], scores[3:]]
    kept = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["completion"] for row in kept] == texts
    assert [row["task_id"] for row in kept] == [dirty[0].task_id] * 3 + [clean[0].task_id]


def test_the_supervised_text_ends_with_the_gold_set() -> None:
    rows = train_mod.load_train()[:3]
    for (task, _trace), text, prompt in zip(
        rows, train_mod.sft_texts(rows), train_mod.grpo_prompts(rows), strict=True
    ):
        assert text.startswith(prompt + "\n")
        answer = json.loads(text[len(prompt) + 1 :])
        assert len(answer["violations"]) == len(task.violations)
