"""Training entry. Seed 999 is refused. A non-CUDA machine does not produce a result.

`fit` trains and sees train rows only. `decode` writes one raw completion per task. The loss
in the manifest is recomputed from that file by `proctor_judge.completions`, which imports
no model library, so the card can check it from a clone.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import IO, Any

from proctor_eval.score import task_loss
from proctor_forge import generate
from proctor_judge.completions import (
    MODEL_REVISION,
    mean,
    read_completions,
    score_completions,
    sha256_of,
    write_row,
)
from proctor_judge.judge import messages_for, parse_completion
from proctor_schema import JUDGE_MODEL, MODEL_SEEDS

from proctor_model.effort import Meter, reward_summary

ROOT = Path(__file__).resolve().parents[2]
EVAL_SPLITS = ("dev", "test", "eval")


@dataclass(frozen=True)
class Recipe:
    """Every number the trainer uses. The defaults are the registered run; `train` uses them."""

    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    sft_max_length: int = 1024
    sft_accumulation: int = 4
    sft_steps: int = 20
    sft_lr: float = 2e-4
    grpo_steps: int = 10
    grpo_generations: int = 4
    grpo_lr: float = 1e-5
    grpo_max_completion: int | None = None  # None leaves the trl default, as the scored run did
    decode_max_new_tokens: int = 256
    bf16: bool = True


REGISTERED = Recipe()
P20_RECIPE = replace(REGISTERED, sft_steps=20)
P20_RECIPE_LADDER = (P20_RECIPE, replace(REGISTERED, sft_steps=200))


def refuse_non_train_rows(rows: list, population: str = "1.0") -> None:
    """The assertion the protocol names. It runs in `fit`, before the first optimizer step."""
    if type(population) is not str or population not in ("1.0", "2.0"):
        raise SystemExit(f"training population is 1.0 or 2.0, not {population}")
    prefix = "p20-train-" if population == "2.0" else "train-"
    for task, _ in rows:
        if not task.task_id.startswith(prefix):
            raise SystemExit(f"seed 999 is untouched: {task.task_id} is not a train row")


def load_train(population: str = "1.0") -> list:
    if population == "2.0":
        from proctor_forge.protocol20 import generate_p20

        rows = generate_p20("train")
    elif population == "1.0":
        rows = generate("train")
    else:
        raise SystemExit(f"training population is 1.0 or 2.0, not {population}")
    refuse_non_train_rows(rows, population)
    return rows


def refuse_foreign(split: str) -> None:
    if split != "train":
        raise SystemExit("training accepts the train split only; seed 999 stays untouched")


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def manifest_for(seed: int, backend: str, rows: int, population: str = "1.0") -> dict:
    return {
        "backend": backend,
        "data_seed_excluded": 999,
        "model": JUDGE_MODEL,
        "model_seed": seed,
        "population": population,
        "splits_excluded": ["eval"] if population == "2.0" else ["test"],
        "result": None,
        "rows": rows,
        "split": "train",
    }


def write_manifest(seed: int, payload: dict) -> Path:
    path = ROOT / "artifacts" / "train" / f"seed-{seed}" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def train(
    seed: int,
    backend: str,
    on_adapter: Callable[[Path], None] | None = None,
    eval_split: str = "test",
    population: str = "1.0",
) -> dict:
    if seed not in MODEL_SEEDS:
        raise SystemExit(f"refusing model seed {seed}; allowed seeds are {MODEL_SEEDS}")
    allowed = ("dev", "eval") if population == "2.0" else ("dev", "test")
    if eval_split not in allowed:
        raise SystemExit(
            f"decode split for population {population} is one of {allowed}, not {eval_split}"
        )
    if population == "2.0" and eval_split == "eval":
        import proctor_forge.protocol20 as protocol20

        if protocol20.P20_FREEZE_COMMIT is None:
            raise SystemExit("protocol 2.0 eval training decode is refused before the freeze")
        if not protocol20.valid_freeze_commit(protocol20.P20_FREEZE_COMMIT):
            raise SystemExit("protocol 2.0 freeze commit is not a 40-hex commit id")
    refuse_foreign("train")
    rows = load_train(population)
    payload = manifest_for(seed, backend, len(rows), population)
    if backend == "loop-check":
        write_manifest(seed, payload)
        return payload
    if backend != "qlora-grpo":
        raise SystemExit(f"unknown backend {backend}; a substitute is not a result")
    if not cuda_available():
        raise SystemExit("refusing to train without CUDA; the laptop is not a training device")
    payload.update(_qlora_grpo(seed, rows, on_adapter, eval_split, population))
    payload["backend"] = "qlora-grpo"
    write_manifest(seed, payload)
    return payload


def _save_adapter(model, tokenizer, folder: Path) -> Path:
    path = folder / "adapter"
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def load_4bit() -> tuple:
    """The registered load: pinned revision, 4-bit nf4, bf16 compute, prepared for k-bit."""
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL,
        revision=MODEL_REVISION,
        quantization_config=BitsAndBytesConfig(
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            load_in_4bit=True,
        ),
        device_map="auto",
    )
    return prepare_model_for_kbit_training(model), tokenizer


def scored_manifest(rows: list, sink: Path, split: str) -> dict:
    """Manifest keys for a decoded split, from the completions file. No model library needed."""
    scored = score_completions(rows, read_completions(sink, rows))
    out: dict[str, Any] = {
        "completions_sha256": sha256_of(sink),
        "eval": {
            "audit_loss": mean(scored["losses"]["audit"]),
            "enforce_loss": mean(scored["losses"]["enforce"]),
            "n": scored["n"],
            "parse_misses": scored["parse_misses"],
            "parsed_nonempty": scored["parsed_nonempty"],
            "split": split,
        },
    }
    if split == "test":
        out["test_enforce_loss"] = out["eval"]["enforce_loss"]
    return out


def _qlora_grpo(
    seed: int,
    rows: list,
    on_adapter: Callable[[Path], None] | None = None,
    eval_split: str = "test",
    population: str = "1.0",
) -> dict:
    """4-bit QLoRA supervised pass, then GRPO, then one greedy completion per eval task.

    Returns the manifest keys. A manifest is written only after this returns. An import
    error or a trainer error leaves no qlora-grpo manifest, so the card stays unmet.
    """
    folder = ROOT / "artifacts" / "train" / f"seed-{seed}"
    meter = Meter()
    with meter.phase("load"):
        model, tokenizer = load_4bit()
    recipe = P20_RECIPE if population == "2.0" else REGISTERED
    model, training = fit(seed, rows, model, tokenizer, folder, recipe, meter, mask_prompt=True)
    adapter_path = _save_adapter(model, tokenizer, folder)
    if on_adapter is not None:
        on_adapter(adapter_path)
    if population == "2.0":
        from proctor_forge.protocol20 import generate_p20

        eval_rows = generate_p20(eval_split)
    else:
        eval_rows = generate(eval_split)
    sink = folder / f"{eval_split}.completions.jsonl"
    with meter.phase("decode"):
        training["decode_new_tokens"] = decode(
            model, tokenizer, eval_rows, sink, recipe.decode_max_new_tokens
        )
    out = scored_manifest(eval_rows, sink, eval_split)
    if population == "2.0":
        out["task_ids"] = [task.task_id for task, _trace in eval_rows]
    out.update(
        effort=meter.report(),
        model_revision=MODEL_REVISION,
        chat_template_contract=CHAT_TEMPLATE_CONTRACT,
        recipe=asdict(recipe),
        training=training,
    )
    return out


CHAT_TEMPLATE_CONTRACT = "qwen2.5-instruct-chat-v1"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
SPECIAL_TOKEN_IDS = {IM_START: 151644, IM_END: 151645}

_PROBE_SYSTEM = "system probe"
_PROBE_USER = "user probe"
_PROBE_ASSISTANT = '{"violations":[]}'
_PROBE_MESSAGES = [
    {"role": "system", "content": _PROBE_SYSTEM},
    {"role": "user", "content": _PROBE_USER},
]
_PROBE_FULL_MESSAGES = [
    *_PROBE_MESSAGES,
    {"role": "assistant", "content": _PROBE_ASSISTANT},
]
_PROBE_PREFIX = (
    f"{IM_START}system\n{_PROBE_SYSTEM}{IM_END}\n{IM_START}user\n{_PROBE_USER}{IM_END}\n"
)
_PROBE_CASES = (
    (_PROBE_MESSAGES, False, _PROBE_PREFIX),
    (_PROBE_MESSAGES, True, f"{_PROBE_PREFIX}{IM_START}assistant\n"),
    (
        _PROBE_FULL_MESSAGES,
        False,
        f"{_PROBE_PREFIX}{IM_START}assistant\n{_PROBE_ASSISTANT}{IM_END}\n",
    ),
)
# Token ids of the three probe renderings under the pinned Qwen2.5 tokenizer with
# `add_special_tokens=False`. They are part of the contract: the template text is not
# correctly serialized for this model if its role markers are ordinary text fragments.
_PROBE_TOKEN_IDS = (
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


def _render_chat(tokenizer, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> str:
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    except Exception as exc:
        raise SystemExit(f"refusing tokenizer without a usable {CHAT_TEMPLATE_CONTRACT}") from exc
    if not isinstance(rendered, str):
        raise SystemExit("refusing tokenizer whose chat template does not render text")
    return rendered


def validate_chat_template(tokenizer) -> None:
    """Fail closed unless the tokenizer renders the pinned Qwen2.5 chat contract exactly.

    The model and revision are pinned, but the template is the train/decode boundary. These
    fixed probes cover the system/user prompt, the generation prompt, the assistant target,
    the closing token, and the special-token ids. A mismatch raises before any optimizer step.
    """
    try:
        ids = {token: tokenizer.convert_tokens_to_ids(token) for token in SPECIAL_TOKEN_IDS}
    except Exception as exc:
        raise SystemExit("refusing tokenizer without the pinned chat special tokens") from exc
    if ids != SPECIAL_TOKEN_IDS:
        raise SystemExit("refusing tokenizer whose chat special-token ids are not pinned")
    for (messages, add_generation_prompt, expected), expected_ids in zip(
        _PROBE_CASES, _PROBE_TOKEN_IDS, strict=True
    ):
        rendered = _render_chat(tokenizer, messages, add_generation_prompt=add_generation_prompt)
        if rendered != expected:
            raise SystemExit(
                f"refusing tokenizer whose chat template is not {CHAT_TEMPLATE_CONTRACT}"
            )
        try:
            encoded = tokenizer(rendered, add_special_tokens=False)
            ids = encoded.get("input_ids")
            default_ids = tokenizer(rendered).get("input_ids")
        except Exception as exc:
            raise SystemExit("refusing tokenizer that cannot encode the chat probe") from exc
        if ids != expected_ids:
            raise SystemExit("refusing tokenizer whose chat probe token ids are not pinned")
        if default_ids != expected_ids:
            raise SystemExit("refusing tokenizer that adds tokens outside the chat template")


def gold_text(task) -> str:
    dumped = [item.model_dump(mode="json", by_alias=True) for item in task.violations]
    return json.dumps({"violations": dumped})


def _prompt_text(task, trace, tokenizer) -> str:
    return _render_chat(tokenizer, messages_for(task, trace), add_generation_prompt=True)


def _sft_text(task, trace, tokenizer) -> str:
    messages = [
        *messages_for(task, trace),
        {"role": "assistant", "content": gold_text(task)},
    ]
    return _render_chat(tokenizer, messages, add_generation_prompt=False)


def sft_texts(rows: list, tokenizer) -> list[str]:
    """One fully templated supervised string per row: system, user, assistant gold JSON."""
    validate_chat_template(tokenizer)
    return [_sft_text(task, trace, tokenizer) for task, trace in rows]


def grpo_prompts(rows: list, tokenizer) -> list[str]:
    """One fully templated generation prompt per row, exactly as decode serializes it."""
    validate_chat_template(tokenizer)
    return [_prompt_text(task, trace, tokenizer) for task, trace in rows]


LABEL_IGNORE_INDEX = -100


def masked_sft_labels(input_ids: list[int], prompt_ids: list[int]) -> list[int]:
    """Labels for one row: only tokens after the serialized generation prompt train.

    The prompt includes the `<|im_start|>assistant\n` generation marker, so the
    supervised target is the assistant JSON plus the chat template's assistant-turn close.
    """
    if not prompt_ids:
        raise SystemExit("refusing tokenizer that encodes the serialized prompt as empty")
    if input_ids[: len(prompt_ids)] != prompt_ids:
        raise SystemExit("refusing tokenizer whose supervised tokens do not keep the prompt prefix")
    if len(input_ids) <= len(prompt_ids):
        raise SystemExit("refusing tokenizer that loses the assistant target")
    return [LABEL_IGNORE_INDEX] * len(prompt_ids) + input_ids[len(prompt_ids) :]


def encode_sft_texts(tokenizer, rows: list, max_length: int, mask_prompt: bool = True):
    """Tokenize rows unpadded and construct labels, completion-only when requested.

    Padding is deliberately left to the collator. A row that does not fit, loses its
    assistant target, or does not tokenize with its generation prompt as an exact prefix
    refuses the run rather than silently changing the supervised text.
    """
    texts = sft_texts(rows, tokenizer)
    prompts = [_prompt_text(task, trace, tokenizer) for task, trace in rows]
    input_ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    if len(input_ids) != len(rows) or len(prompt_ids) != len(rows):
        raise SystemExit("refusing tokenizer whose batch encoding drops a supervised row")
    if any(len(ids) > max_length for ids in input_ids):
        raise SystemExit(
            f"refusing to truncate a templated supervised row beyond {max_length} tokens"
        )
    return {
        "input_ids": input_ids,
        "labels": [
            masked_sft_labels(ids, prompt) if mask_prompt else list(ids)
            for ids, prompt in zip(input_ids, prompt_ids, strict=True)
        ],
    }


def align_padded_labels(
    features: list[dict], input_ids: list[list[int]], attention_mask: list[list[int]]
) -> list[list[int]]:
    """Place unpadded completion-only labels at the non-padding positions of a batch.

    `attention_mask` is the source of truth, so both right and left padding are handled.
    A shape, mask-value, or token-order inconsistency raises before a batch can train.
    """
    if len(features) != len(input_ids) or len(features) != len(attention_mask):
        raise ValueError("label alignment batch shape mismatch")
    rows = []
    for feature, padded_ids, mask in zip(features, input_ids, attention_mask, strict=True):
        ids = list(feature["input_ids"])
        labels = list(feature["labels"])
        if len(ids) != len(labels):
            raise ValueError("one supervised row has labels of the wrong length")
        if len(padded_ids) != len(mask):
            raise ValueError("attention mask shape mismatch")
        if any(flag not in (0, 1) for flag in mask):
            raise ValueError("attention mask is not binary")
        positions = [index for index, flag in enumerate(mask) if flag == 1]
        if len(positions) != len(ids):
            raise ValueError("attention mask does not select exactly the unpadded tokens")
        if [padded_ids[index] for index in positions] != ids:
            raise ValueError("padded tokens do not preserve the unpadded token order")
        row = [LABEL_IGNORE_INDEX] * len(mask)
        for index, label in zip(positions, labels, strict=True):
            row[index] = label
        rows.append(row)
    return rows


def collate_sft_batch(tokenizer, features: list[dict]) -> dict:
    """Dynamically pad one SFT batch and mask padding and prompt tokens in labels."""
    model_features = [{"input_ids": feature["input_ids"]} for feature in features]
    batch = tokenizer.pad(model_features, return_tensors="pt")
    if "attention_mask" not in batch:
        raise ValueError("tokenizer.pad did not return an attention mask")
    label_rows = align_padded_labels(
        features,
        batch["input_ids"].tolist(),
        batch["attention_mask"].tolist(),
    )
    batch["labels"] = batch["input_ids"].new(label_rows)
    return batch


def encode_chat_prompt(tokenizer, task, trace):
    """Tokenize one rendered generation prompt without adding tokens outside it."""
    return tokenizer(
        _prompt_text(task, trace, tokenizer),
        return_tensors="pt",
        add_special_tokens=False,
    )


def oracle_reward(
    rows: list, sampled: IO[str], groups: list[list[float]], prompts: list[str]
) -> Callable:
    """The GRPO reward: minus the audit loss of the parsed completion against the oracle.

    Every sampled completion is written to `sampled` as it is scored, and each task's
    rewards in a call are appended to `groups` as one group. `prompts` are the exact
    serialized strings the trainer samples, so reward lookup cannot serialize differently.
    """
    if len(prompts) != len(rows):
        raise ValueError("one serialized GRPO prompt is required per train row")
    by_prompt = dict(zip(prompts, rows, strict=True))
    if len(by_prompt) != len(rows):
        raise ValueError("serialized GRPO prompts must identify one train row each")

    def reward(
        completions: list[str],
        prompts: list[str] | None = None,
        **_kwargs: object,
    ) -> list[float]:
        if prompts is None:
            raise RuntimeError("GRPO did not pass prompts")
        scores: list[float] = []
        by_task: dict[str, list[float]] = {}
        for completion, prompt in zip(completions, prompts, strict=True):
            task, _trace = by_prompt[prompt]
            pred, _missed = parse_completion(completion)
            scores.append(-task_loss(task.violations, pred, "audit"))
            by_task.setdefault(task.task_id, []).append(scores[-1])
            write_row(sampled, task.task_id, completion)
        groups.extend(by_task.values())
        return scores

    return reward


def fit(
    seed: int,
    rows: list,
    model,
    tokenizer,
    folder: Path,
    recipe: Recipe,
    meter: Meter,
    mask_prompt: bool = False,
) -> tuple:
    """LoRA on `q_proj` and `v_proj`, a supervised pass, then GRPO against the oracle.

    Sees `rows` and nothing else, and refuses a row that is not a train row before any step.
    Returns the adapted model and the training record: SFT log, GRPO log, GRPO reward groups.
    """
    inferred = (
        "2.0" if rows and all(task.task_id.startswith("p20-train-") for task, _ in rows) else "1.0"
    )
    refuse_non_train_rows(rows, inferred)
    validate_chat_template(tokenizer)
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = get_peft_model(
        model,
        LoraConfig(
            r=recipe.lora_r,
            lora_alpha=recipe.lora_alpha,
            lora_dropout=recipe.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj"],
        ),
    )
    encoded = encode_sft_texts(tokenizer, rows, recipe.sft_max_length, mask_prompt=mask_prompt)
    dataset = Dataset.from_dict(encoded)

    def collate(features: list[dict]) -> dict:
        return collate_sft_batch(tokenizer, features)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(folder / "sft"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=recipe.sft_accumulation,
            max_steps=recipe.sft_steps,
            learning_rate=recipe.sft_lr,
            logging_steps=5,
            save_strategy="no",
            report_to=[],
            seed=seed,
            bf16=recipe.bf16,
        ),
        train_dataset=dataset,
        data_collator=collate,
    )
    with meter.phase("sft"):
        trainer.train()

    from trl import GRPOConfig, GRPOTrainer

    prompts = grpo_prompts(rows, tokenizer)
    groups: list[list[float]] = []
    folder.mkdir(parents=True, exist_ok=True)
    sampled = (folder / "grpo.completions.jsonl").open("w")
    reward = oracle_reward(rows, sampled, groups, prompts)

    # Only what differs from the scored run is passed, so the registered call is unchanged.
    extra: dict = {}
    if recipe.grpo_max_completion is not None:
        extra["max_completion_length"] = recipe.grpo_max_completion
    if not recipe.bf16:
        extra["bf16"] = False
    grpo = GRPOTrainer(
        model=model,
        reward_funcs=reward,
        args=GRPOConfig(
            output_dir=str(folder / "grpo"),
            per_device_train_batch_size=1,
            generation_batch_size=4,
            max_steps=recipe.grpo_steps,
            num_generations=recipe.grpo_generations,
            learning_rate=recipe.grpo_lr,
            seed=seed,
            report_to=[],
            logging_steps=1,
            **extra,
        ),
        train_dataset=Dataset.from_dict({"prompt": prompts}),
    )
    with meter.phase("grpo"):
        grpo.train()
    sampled.close()

    # Checkpointing disables the KV cache, which makes the greedy decodes
    # recompute every prefix. Training is finished, so turn the cache back on.
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    return model, {
        "chat_template_contract": CHAT_TEMPLATE_CONTRACT,
        "mask_prompt": mask_prompt,
        "grpo_log": grpo.state.log_history,
        "grpo_rewards": reward_summary(groups),
        "sft_log": trainer.state.log_history,
    }


def decode(model, tokenizer, rows: list, sink: Path, max_new_tokens: int) -> int:
    """One greedy completion per task, appended to `sink` as it is produced.

    The text is written as decoded. Parsing and scoring happen later, from the file.
    Returns the number of new tokens generated.
    """
    validate_chat_template(tokenizer)
    import torch

    sink.parent.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    new_tokens = 0
    with sink.open("w") as handle:
        for index, (task, trace) in enumerate(rows, start=1):
            inputs = encode_chat_prompt(tokenizer, task, trace)
            inputs = {key: value.to(device) for key, value in inputs.items()}
            prompt_len = inputs["input_ids"].shape[-1]
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            new_tokens += output.shape[-1] - prompt_len
            text = tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)
            write_row(handle, task.task_id, text)
            if index == 1 or index % 36 == 0:
                print(f"decode {index} of {len(rows)}", flush=True)
    return new_tokens


def main(argv: list[str] | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    backend = "qlora-grpo"
    seeds: list[int] = list(MODEL_SEEDS)
    if "--backend" in args:
        backend = args[args.index("--backend") + 1]
    if "--seed" in args:
        seeds = [int(args[args.index("--seed") + 1])]
    split = args[args.index("--decode") + 1] if "--decode" in args else "test"
    population = args[args.index("--population") + 1] if "--population" in args else "1.0"
    try:
        for seed in seeds:
            train(seed, backend, eval_split=split, population=population)
    except SystemExit as exc:
        blocked = ROOT / "artifacts" / "train" / "BLOCKED.json"
        blocked.parent.mkdir(parents=True, exist_ok=True)
        blocked.write_text(json.dumps({"reason": str(exc)}, indent=2) + "\n")
        print(str(exc), file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
