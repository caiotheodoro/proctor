"""Seed 999 never enters a training manifest, and the recipe and the pins stay where they are."""

import inspect
import json
import re
from dataclasses import asdict
from pathlib import Path

import proctor_model.train as train_mod
import pytest
from proctor_eval import cli as card_cli
from proctor_forge import generate
from proctor_judge.completions import MODEL_REVISION, write_row
from proctor_judge.judge import user_message
from proctor_model.effort import LIBRARIES, Meter, reward_summary, versions
from proctor_schema import JUDGE_MODEL, JUDGE_SYSTEM, MODEL_SEEDS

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
PROBE_TOKEN_IDS = (
    [151644, 8948, 198, 8948, 21730, 151645, 198, 151644, 872, 198, 872, 21730, 151645, 198],
    [
        151644,
        8948,
        198,
        8948,
        21730,
        151645,
        198,
        151644,
        872,
        198,
        872,
        21730,
        151645,
        198,
        151644,
        77091,
        198,
    ],
    [
        151644,
        8948,
        198,
        8948,
        21730,
        151645,
        198,
        151644,
        872,
        198,
        872,
        21730,
        151645,
        198,
        151644,
        77091,
        198,
        4913,
        55151,
        804,
        788,
        66277,
        151645,
        198,
    ],
)


class ChatTokenizer:
    """A tokenizer double for the pinned Qwen2.5 chat contract, plus negative fixtures."""

    def __init__(self, mode: str = "gold") -> None:
        self.mode = mode
        self.pad_token = "<|endoftext|>"
        self.eos_token = "<|im_end|>"
        self.encode_calls: list[tuple[object, dict]] = []

    def convert_tokens_to_ids(self, token: str) -> int | None:
        ids = {"<|im_start|>": 151644, "<|im_end|>": 151645}
        if self.mode == "wrong_ids":
            ids["<|im_end|>"] = 151643
        return ids.get(token)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert tokenize is False
        if self.mode == "raw_concat":
            return "\n".join(message["content"] for message in messages)
        rendered = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in messages
        )
        if self.mode == "missing_close" and messages[-1]["role"] == "assistant":
            rendered = rendered.removesuffix("<|im_end|>\n") + "\n"
        if add_generation_prompt and self.mode != "missing_generation":
            rendered += "<|im_start|>assistant\n"
        return rendered

    def encode_one(self, text: str, kwargs: dict) -> list[int]:
        ids = []
        for (_messages, _add_generation, expected), expected_ids in zip(
            train_mod._PROBE_CASES, PROBE_TOKEN_IDS, strict=True
        ):
            if text == expected:
                ids = list(expected_ids)
                break
        if not ids:
            # Deterministic fixed-width chunks inside lines are enough for non-probe rows.
            # The generation prompt ends at a line boundary, so this double preserves the
            # exact-prefix property the supervised encoder must verify.
            ids = [
                2000 + sum((index + 1) * ord(char) for index, char in enumerate(chunk)) % 100000
                for line in text.splitlines(keepends=True)
                for start in range(0, len(line), 8)
                for chunk in [line[start : start + 8]]
            ]
        if self.mode == "wrong_tokenization":
            ids[0] = 0
        if self.mode == "adds_special" and "add_special_tokens" not in kwargs:
            ids = [151643, *ids]
        return ids

    def __call__(self, text: object, **kwargs: object) -> dict:
        self.encode_calls.append((text, kwargs))
        if isinstance(text, str):
            return {"input_ids": self.encode_one(text, kwargs)}
        if isinstance(text, list):
            if self.mode == "long_encoding":
                length = train_mod.REGISTERED.sft_max_length + 1
                return {"input_ids": [[0] * length for _ in text]}
            return {"input_ids": [self.encode_one(item, kwargs) for item in text]}
        return {"input_ids": [[0]]}


class _Saved:
    def save_pretrained(self, path: Path) -> None:
        (Path(path) / "saved").write_text("x")


def _stub_gpu_run(monkeypatch, tmp_path, seen: dict) -> None:
    """Stand-ins for the three functions that need a GPU. Everything between them is real."""

    def fit(seed, rows, model, tokenizer, folder, recipe, meter, mask_prompt=False):
        seen.update(ids={task.task_id for task, _ in rows}, recipe=recipe, mask_prompt=mask_prompt)
        with meter.phase("sft"):
            pass
        return model, {
            "chat_template_contract": train_mod.CHAT_TEMPLATE_CONTRACT,
            "mask_prompt": mask_prompt,
            "grpo_rewards": reward_summary([[0.0, -1.0]]),
        }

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
    assert seen["mask_prompt"] is True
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
    assert payload["training"]["chat_template_contract"] == train_mod.CHAT_TEMPLATE_CONTRACT
    assert payload["training"]["mask_prompt"] is True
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


def test_the_chat_template_golden_serialization_is_exact() -> None:
    assert train_mod._PROBE_TOKEN_IDS == PROBE_TOKEN_IDS
    rows = train_mod.load_train()[:1]
    task, trace = rows[0]
    tokenizer = ChatTokenizer()
    prompt = train_mod.grpo_prompts(rows, tokenizer)[0]
    expected = (
        f"<|im_start|>system\n{JUDGE_SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{user_message(task, trace)}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert prompt == expected

    target = train_mod.gold_text(task)
    supervised = train_mod.sft_texts(rows, tokenizer)[0]
    assert supervised == prompt + target + "<|im_end|>\n"
    assert json.loads(target)["violations"] == [
        item.model_dump(mode="json", by_alias=True) for item in task.violations
    ]
    raw_concatenation = f"{JUDGE_SYSTEM}\n{user_message(task, trace)}\n{target}"
    assert supervised != raw_concatenation
    assert prompt != raw_concatenation


@pytest.mark.parametrize(
    "mode",
    [
        "raw_concat",
        "missing_generation",
        "missing_close",
        "wrong_ids",
        "wrong_tokenization",
        "adds_special",
    ],
)
def test_chat_template_negative_fixtures_are_refused(mode) -> None:
    with pytest.raises(SystemExit, match="refusing tokenizer"):
        train_mod.validate_chat_template(ChatTokenizer(mode))


def test_fit_refuses_a_wrong_chat_template_before_importing_training_libraries() -> None:
    rows = train_mod.load_train()[:1]
    with pytest.raises(SystemExit, match="chat template"):
        train_mod.fit(
            11,
            rows,
            None,
            ChatTokenizer("raw_concat"),
            Path("unused"),
            train_mod.REGISTERED,
            Meter(),
        )


def test_decode_refuses_a_wrong_chat_template_before_importing_torch(tmp_path) -> None:
    with pytest.raises(SystemExit, match="chat template"):
        train_mod.decode(None, ChatTokenizer("raw_concat"), [], tmp_path / "out.jsonl", 1)
    assert not (tmp_path / "out.jsonl").exists()


def test_tokenization_adds_no_tokens_outside_the_rendered_template() -> None:
    rows = train_mod.load_train()[:2]
    tokenizer = ChatTokenizer()
    rendered = train_mod.sft_texts(rows, tokenizer)
    prompts = [train_mod._prompt_text(task, trace, tokenizer) for task, trace in rows]
    tokenizer.encode_calls.clear()
    encoded = train_mod.encode_sft_texts(tokenizer, rows, train_mod.REGISTERED.sft_max_length)
    assert tokenizer.encode_calls[-2:] == [
        (rendered, {"add_special_tokens": False}),
        (prompts, {"add_special_tokens": False}),
    ]
    assert set(encoded) == {"input_ids", "labels"}
    assert "attention_mask" not in encoded

    task, trace = rows[0]
    prompt = train_mod.grpo_prompts([rows[0]], tokenizer)[0]
    tokenizer.encode_calls.clear()
    train_mod.encode_chat_prompt(tokenizer, task, trace)
    text, kwargs = tokenizer.encode_calls[-1]
    assert text == prompt
    assert kwargs == {"return_tensors": "pt", "add_special_tokens": False}

    with pytest.raises(SystemExit, match="refusing to truncate"):
        train_mod.encode_sft_texts(
            ChatTokenizer("long_encoding"), rows, train_mod.REGISTERED.sft_max_length
        )


def test_sft_labels_mask_every_prompt_token_and_keep_only_the_assistant_target() -> None:
    rows = train_mod.load_train()[:3]
    tokenizer = ChatTokenizer()
    encoded = train_mod.encode_sft_texts(tokenizer, rows, train_mod.REGISTERED.sft_max_length)
    prompt_texts = [train_mod._prompt_text(task, trace, tokenizer) for task, trace in rows]
    prompt_ids = tokenizer(prompt_texts, add_special_tokens=False)["input_ids"]
    for ids, prompts, labels in zip(
        encoded["input_ids"], prompt_ids, encoded["labels"], strict=True
    ):
        assert len(ids) == len(labels)
        assert len(ids) > len(prompts)
        assert labels[: len(prompts)] == [train_mod.LABEL_IGNORE_INDEX] * len(prompts)
        assert labels[len(prompts) :] == ids[len(prompts) :]
        assert train_mod.LABEL_IGNORE_INDEX not in labels[len(prompts) :]


class TensorDouble:
    def __init__(self, rows: list[list[int]]) -> None:
        self.rows = [list(row) for row in rows]

    def tolist(self) -> list[list[int]]:
        return [list(row) for row in self.rows]

    def new(self, rows: list[list[int]]) -> "TensorDouble":
        return TensorDouble(rows)


class RightPaddingTokenizer:
    def pad(self, features: list[dict], return_tensors: str) -> dict:
        assert return_tensors == "pt"
        assert all(set(feature) == {"input_ids"} for feature in features)
        width = max(len(feature["input_ids"]) for feature in features)
        input_ids = []
        attention = []
        for feature in features:
            ids = list(feature["input_ids"])
            padding = width - len(ids)
            input_ids.append([*ids, *([0] * padding)])
            attention.append([*([1] * len(ids)), *([0] * padding)])
        return {"input_ids": TensorDouble(input_ids), "attention_mask": TensorDouble(attention)}


def test_the_sft_collator_masks_prompt_and_padding_instead_of_cloning_input_ids() -> None:
    features = [
        {"input_ids": [10, 11, 12, 13], "labels": [-100, -100, 12, 13]},
        {"input_ids": [20, 21, 22, 23, 24], "labels": [-100, -100, -100, 23, 24]},
    ]
    batch = train_mod.collate_sft_batch(RightPaddingTokenizer(), features)
    assert batch["input_ids"].tolist() == [[10, 11, 12, 13, 0], [20, 21, 22, 23, 24]]
    assert batch["labels"].tolist() == [
        [-100, -100, 12, 13, -100],
        [-100, -100, -100, 23, 24],
    ]
    assert batch["labels"].tolist() != batch["input_ids"].tolist()


def test_label_alignment_masks_padding_under_right_and_left_padding() -> None:
    features = [
        {"input_ids": [10, 11, 12, 13], "labels": [-100, -100, 12, 13]},
        {"input_ids": [20, 21, 22, 23, 24], "labels": [-100, -100, -100, 23, 24]},
    ]
    right = train_mod.align_padded_labels(
        features,
        [[10, 11, 12, 13, 0], [20, 21, 22, 23, 24]],
        [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]],
    )
    assert right == [
        [-100, -100, 12, 13, -100],
        [-100, -100, -100, 23, 24],
    ]
    left = train_mod.align_padded_labels(
        features,
        [[0, 10, 11, 12, 13], [20, 21, 22, 23, 24]],
        [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
    )
    assert left == [
        [-100, -100, -100, 12, 13],
        [-100, -100, -100, 23, 24],
    ]


def test_label_boundary_and_padding_inconsistencies_fail_closed() -> None:
    with pytest.raises(SystemExit, match="prompt prefix"):
        train_mod.masked_sft_labels([1, 2, 3], [1, 9])
    with pytest.raises(SystemExit, match="loses the assistant target"):
        train_mod.masked_sft_labels([1, 2], [1, 2])
    feature = {"input_ids": [10, 11], "labels": [-100, 11]}
    with pytest.raises(ValueError, match="does not select exactly"):
        train_mod.align_padded_labels([feature], [[10, 11, 0]], [[1, 1, 1]])
    with pytest.raises(ValueError, match="preserve the unpadded token order"):
        train_mod.align_padded_labels([feature], [[10, 99, 0]], [[1, 1, 0]])


def test_the_reward_is_minus_the_audit_loss_and_every_sample_is_kept(tmp_path) -> None:
    rows = train_mod.load_train()
    dirty = next(pair for pair in rows if pair[0].violations)
    clean = next(pair for pair in rows if not pair[0].violations)
    gold = json.dumps(
        {"violations": [v.model_dump(mode="json", by_alias=True) for v in dirty[0].violations]}
    )
    prompt_texts = train_mod.grpo_prompts(rows, ChatTokenizer())
    prompts = dict(zip([task.task_id for task, _ in rows], prompt_texts, strict=True))
    groups: list[list[float]] = []
    path = tmp_path / "grpo.completions.jsonl"
    with path.open("w") as sampled:
        with pytest.raises(ValueError, match="one serialized GRPO prompt"):
            train_mod.oracle_reward(rows, sampled, groups, prompt_texts[:-1])
        with pytest.raises(ValueError, match="identify one train row"):
            train_mod.oracle_reward(rows, sampled, groups, [prompt_texts[0]] * len(rows))
        reward = train_mod.oracle_reward(rows, sampled, groups, prompt_texts)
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
    tokenizer = ChatTokenizer()
    for (task, _trace), text, prompt in zip(
        rows,
        train_mod.sft_texts(rows, tokenizer),
        train_mod.grpo_prompts(rows, tokenizer),
        strict=True,
    ):
        assert text.startswith(prompt)
        answer_with_close = text[len(prompt) :]
        assert answer_with_close.endswith("<|im_end|>\n")
        answer = json.loads(answer_with_close.removesuffix("<|im_end|>\n"))
        assert len(answer["violations"]) == len(task.violations)


def test_population_2_0_loop_check_binds_the_population(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(train_mod, "ROOT", tmp_path)
    rows = generate("train")[:1]
    rows[0] = (rows[0][0].model_copy(update={"task_id": "p20-train-fixture-00"}), rows[0][1])
    monkeypatch.setattr(train_mod, "load_train", lambda population="1.0": rows)
    payload = train_mod.train(11, "loop-check", eval_split="dev", population="2.0")
    assert payload["population"] == "2.0"
    assert payload["split"] == "train"


def test_population_2_0_refuses_test_decode_before_eval_exists() -> None:
    with pytest.raises(SystemExit, match="decode split"):
        train_mod.train(11, "loop-check", eval_split="test", population="2.0")


def test_p20_recipe_ladder_is_fixed_and_not_a_recipe_field() -> None:
    assert train_mod.P20_RECIPE_LADDER[0].sft_steps == 20
    assert train_mod.P20_RECIPE_LADDER[1].sft_steps == 200
    assert "mask_prompt" not in asdict(train_mod.REGISTERED)


def test_fit_exposes_mask_prompt_and_modal_routes_protocol20_evidence() -> None:
    assert inspect.signature(train_mod.fit).parameters["mask_prompt"].default is False
    source = (ROOT / "cloud" / "modal_train.py").read_text()
    assert 'stage = "pilot" if split == "dev" else "train"' in source
    assert 'Path("evidence") / "protocol20" / stage / f"seed-{item}"' in source
