"""Type-exact validation helpers for protocol 2.0 scientific machinery."""

from __future__ import annotations

import math
import re
from typing import Any, TypeGuard, cast

from proctor_forge.protocol20 import P20_BOOTSTRAP_SEED, P20_ROWS_PER_KEY, keys_by_split
from proctor_schema import JUDGE_MODEL, MODEL_SEEDS

from proctor_eval.strict_json import strict_json_value_equal

P20_RESAMPLES = 10_000


def _exact_int(value: object) -> TypeGuard[int]:
    return type(value) is int


def _exact_bool(value: object) -> TypeGuard[bool]:
    return type(value) is bool


def _exact_str(value: object) -> TypeGuard[str]:
    return type(value) is str


def _finite_number(value: object) -> TypeGuard[int | float]:
    if type(value) not in (int, float):
        return False
    return math.isfinite(float(cast(int | float, value)))


def _number_vector(name: str, value: object, *, nonempty: bool = True) -> list[float]:
    if type(value) is not list or (nonempty and not value):
        raise ValueError(f"{name} is a list of finite numbers")
    if not all(_finite_number(item) for item in value):
        raise ValueError(f"{name} holds a nonnumeric, boolean or nonfinite loss")
    return [float(item) for item in value]


def _string_vector(name: str, value: object, *, nonempty: bool = True) -> list[str]:
    if type(value) is not list or (nonempty and not value):
        raise ValueError(f"{name} is a list of exact strings")
    if not all(_exact_str(item) and bool(item) for item in value):
        raise ValueError(f"{name} holds a non-string or empty item")
    return list(value)


def _hex_digest(value: object) -> bool:
    return _exact_str(value) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _validate_statistical_inputs(
    floors: object,
    model: object,
    clusters: object,
    resamples: object = P20_RESAMPLES,
    seed: object = P20_BOOTSTRAP_SEED,
) -> tuple[dict[str, list[float]], list[float], list[str], int, int]:
    """Exact typed inputs for row-level losses clustered by exact string keys.

    JSON scientific inputs do not use Python's numeric equality tower: booleans, strings,
    NaN and infinities are not counts, probabilities or losses. This validation is the
    fail-closed boundary for both card arithmetic and future admitted evidence.
    """
    if type(floors) is not dict or not floors:
        raise ValueError("floors is a nonempty dict of loss vectors")
    typed_floors: dict[str, list[float]] = {}
    for name, values in floors.items():
        if not _exact_str(name) or not name:
            raise ValueError("floor names are nonempty exact strings")
        typed_floors[name] = _number_vector(f"floor {name}", values)
    typed_model = _number_vector("model", model)
    typed_clusters = _string_vector("clusters", clusters)
    if not _exact_int(resamples):
        raise ValueError("resamples is an exact integer")
    if resamples <= 0:
        raise ValueError("resamples is a positive exact integer")
    if not _exact_int(seed):
        raise ValueError("bootstrap seed is an exact integer")
    expected = len(typed_clusters)
    if len(typed_model) != expected or any(len(v) != expected for v in typed_floors.values()):
        raise ValueError("every loss vector has exactly one value per cluster row")
    return typed_floors, typed_model, typed_clusters, resamples, seed


def _is_exact_string_list(value: object, *, nonempty: bool = True) -> bool:
    return (
        type(value) is list
        and (not nonempty or bool(value))
        and all(_exact_str(item) and bool(item) for item in value)
    )


P20_MANIFEST_KEYS = {
    "backend",
    "chat_template_contract",
    "completions_sha256",
    "data_seed_excluded",
    "effort",
    "eval",
    "model",
    "model_revision",
    "model_seed",
    "population",
    "recipe",
    "result",
    "rows",
    "split",
    "splits_excluded",
    "task_ids",
    "training",
}
P20_EVAL_MANIFEST_KEYS = {
    "audit_loss",
    "enforce_loss",
    "n",
    "parse_misses",
    "parsed_nonempty",
    "split",
}
P20_TRAINING_MANIFEST_KEYS = {
    "chat_template_contract",
    "decode_new_tokens",
    "grpo_log",
    "grpo_rewards",
    "mask_prompt",
    "sft_log",
}
P20_REWARD_MANIFEST_KEYS = {"completions", "dead_groups", "groups", "reward_sd", "rewards"}
P20_EFFORT_MANIFEST_KEYS = {
    "gpu",
    "peak_rss_mb",
    "phases",
    "platform",
    "python",
    "versions",
    "wall_s",
}
P20_PHASE_KEYS = {"cpu_s", "wall_s"}
P20_GPU_KEYS = {"name", "peak_allocated_mb", "peak_reserved_mb", "total_mb"}

# The evaluator owns the serialized admission schema so eval/ does not import model/.  The
# lane tests pin these values to the trainer's dataclass and library list; a drift is a test
# failure before freeze rather than silent evidence admission.
P20_RECIPE_JSON = {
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
P20_TRAINING_LIBRARY_KEYS = {
    "accelerate",
    "bitsandbytes",
    "datasets",
    "jinja2",
    "peft",
    "torch",
    "transformers",
    "trl",
}

# No pre-freeze row schema for either trainer log history is registered anywhere in the
# protocol.  Empty logs in the committed fixtures are therefore admissible, while every
# non-empty row is hard-refused instead of being treated as an opaque evidence object.
# This deliberately rejects foreign keys, numeric overflow such as 1e999, bool/int/float
# confusion, and otherwise plausible-looking trainer telemetry until governance freezes an
# exact row schema with bounded scalar types and ranges.
P20_GRPO_LOG_ROW_SCHEMA: None = None
P20_SFT_LOG_ROW_SCHEMA: None = None


def _exact_key_set(value: object, keys: set[str]) -> bool:
    return type(value) is dict and set(value) == keys


def _nonnegative_number(value: object) -> bool:
    return _finite_number(value) and float(value) >= 0.0


def _nonnegative_int(value: object) -> bool:
    return _exact_int(value) and value >= 0


def _number_list(value: object, *, nested: bool = False) -> bool:
    if type(value) is not list:
        return False
    if nested:
        return all(type(row) is list and all(_finite_number(item) for item in row) for row in value)
    return all(_finite_number(item) for item in value)


def _effort_manifest_exact(effort: object) -> bool:
    """Nested key admission for the trainer's self-reported effort payload."""
    if not _exact_key_set(effort, P20_EFFORT_MANIFEST_KEYS):
        return False
    assert isinstance(effort, dict)
    if not _exact_str(effort["platform"]) or not _exact_str(effort["python"]):
        return False
    if not _nonnegative_number(effort["peak_rss_mb"]) or not _nonnegative_number(effort["wall_s"]):
        return False
    gpu = effort["gpu"]
    if gpu is not None:
        if not _exact_key_set(gpu, P20_GPU_KEYS) or not _exact_str(gpu["name"]):
            return False
        if not all(
            _nonnegative_number(gpu[name])
            for name in ("peak_allocated_mb", "peak_reserved_mb", "total_mb")
        ):
            return False
    phases = effort["phases"]
    if not _exact_key_set(phases, {"decode", "grpo", "load", "sft"}):
        return False
    assert isinstance(phases, dict)
    for phase in phases.values():
        if not _exact_key_set(phase, P20_PHASE_KEYS):
            return False
        if not _nonnegative_number(phase["cpu_s"]) or not _nonnegative_number(phase["wall_s"]):
            return False
    versions = effort["versions"]
    return bool(
        _exact_key_set(versions, P20_TRAINING_LIBRARY_KEYS)
        and all(value is None or _exact_str(value) for value in versions.values())
    )


def _unregistered_training_log_exact(value: object, schema: object) -> bool:
    """Admit only an empty log while its nested row schema is unregistered.

    Returning False for every non-empty row is a refusal at admission, not evidence
    dropping: the caller keeps the bytes, but they never enter admitted scientific inputs.
    """
    if type(value) is not list:
        return False
    if schema is not None:
        return False
    return not value


def _training_manifest_exact(training: object) -> bool:
    if not _exact_key_set(training, P20_TRAINING_MANIFEST_KEYS):
        return False
    assert isinstance(training, dict)
    rewards = training["grpo_rewards"]
    if not _exact_key_set(rewards, P20_REWARD_MANIFEST_KEYS):
        return False
    assert isinstance(rewards, dict)
    return bool(
        training["chat_template_contract"] == "qwen2.5-instruct-chat-v1"
        and training["mask_prompt"] is True
        and _nonnegative_int(training["decode_new_tokens"])
        and _unregistered_training_log_exact(training["grpo_log"], P20_GRPO_LOG_ROW_SCHEMA)
        and _unregistered_training_log_exact(training["sft_log"], P20_SFT_LOG_ROW_SCHEMA)
        and all(
            _nonnegative_int(rewards[name]) for name in ("completions", "dead_groups", "groups")
        )
        and _number_list(rewards["reward_sd"])
        and _number_list(rewards["rewards"], nested=True)
    )


def _recipe_manifest_exact(recipe: object) -> bool:
    """The manifest recipe must equal the registered P20 recipe with JSON-exact typing."""
    return strict_json_value_equal(recipe, P20_RECIPE_JSON)


def _eval_manifest_exact(eval_block: object, row_count: int) -> bool:
    """Exact decoded-split summary typing before any rescore comparison occurs."""
    if not _exact_key_set(eval_block, P20_EVAL_MANIFEST_KEYS) or not _exact_int(row_count):
        return False
    assert isinstance(eval_block, dict)
    n = eval_block["n"]
    parse_misses = eval_block["parse_misses"]
    parsed_nonempty = eval_block["parsed_nonempty"]
    counts_exact = (
        _exact_int(n)
        and n == row_count
        and _exact_int(parse_misses)
        and _exact_int(parsed_nonempty)
        and 0 <= parse_misses <= row_count
        and 0 <= parsed_nonempty <= row_count
        and parse_misses + parsed_nonempty <= row_count
    )
    losses_exact = all(
        type(eval_block[name]) is float
        and _finite_number(eval_block[name])
        and eval_block[name] >= 0.0
        for name in ("audit_loss", "enforce_loss")
    )
    return bool(eval_block["split"] in ("dev", "eval") and counts_exact and losses_exact)


def admit_seed_manifest(
    manifest: dict[str, Any], seed: int, task_ids: list[str], digest: str
) -> bool:
    """Strict exact-key seed-manifest gate. Lookalikes and foreign keys are not evidence."""
    from proctor_judge.completions import MODEL_REVISION

    if type(manifest) is not dict or not _exact_int(seed):
        return False
    if not _exact_key_set(manifest, P20_MANIFEST_KEYS):
        return False
    if not _is_exact_string_list(task_ids) or not _hex_digest(digest):
        return False
    eval_block = manifest.get("eval")
    rows_count = manifest.get("rows")
    if not _exact_int(rows_count) or not _eval_manifest_exact(eval_block, len(task_ids)):
        return False
    return bool(
        manifest.get("backend") == "qlora-grpo"
        and manifest.get("population") == "2.0"
        and manifest.get("model") == JUDGE_MODEL
        and _exact_int(manifest.get("model_seed"))
        and manifest.get("model_seed") in MODEL_SEEDS
        and manifest.get("model_seed") == seed
        and manifest.get("model_revision") == MODEL_REVISION
        and manifest.get("chat_template_contract") == "qwen2.5-instruct-chat-v1"
        and _hex_digest(manifest.get("completions_sha256"))
        and manifest.get("completions_sha256") == digest
        and _is_exact_string_list(manifest.get("task_ids"))
        and manifest.get("task_ids") == task_ids
        and manifest.get("splits_excluded") == ["eval"]
        and _is_exact_string_list(manifest.get("splits_excluded"))
        and manifest.get("data_seed_excluded") == 999
        and _exact_int(manifest.get("data_seed_excluded"))
        and manifest.get("result") is None
        and _exact_int(rows_count)
        and rows_count > 0
        and rows_count == len(keys_by_split()["train"]) * P20_ROWS_PER_KEY["train"]
        and manifest.get("split") == "train"
        and _recipe_manifest_exact(manifest.get("recipe"))
        and _training_manifest_exact(manifest.get("training"))
        and _effort_manifest_exact(manifest.get("effort"))
    )
