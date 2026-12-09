"""Registered constants for protocol 1.5, shared by its scorer modules."""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from proctor_judge.prompt13 import (
    PROMPT_VERSION as PROMPT_VERSION_13,
)
from proctor_judge.prompt13 import (
    RESPONSE_SCHEMA_13,
    SYSTEM_13,
    messages_13,
)
from proctor_judge.prompt14 import (
    PROMPT_VERSION_14,
    RESPONSE_SCHEMA_14_DIRECT,
    SYSTEM_14_DIRECT,
    messages_14,
)

from proctor_eval.external13 import ALPHA
from proctor_eval.score import ROOT

PROTOCOL = "1.5.0"
EVIDENCE = ROOT / "evidence" / "external15"
CARD = ROOT / "EXTERNAL15_CARD.json"
MODEL_FILE = {
    "file": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
    "file_sha256": "e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008",
    "repo": "bartowski/Qwen2.5-14B-Instruct-GGUF",
    "revision": "05244aa5d871c661c80082a15d3bce44714d068d",
}
PROMPTS: dict[str, dict[str, Any]] = {
    "p13_rationale": {
        "messages": messages_13,
        "schema": RESPONSE_SCHEMA_13,
        "system": SYSTEM_13,
        "version": PROMPT_VERSION_13,
    },
    "p14_direct": {
        "messages": messages_14,
        "schema": RESPONSE_SCHEMA_14_DIRECT,
        "system": SYSTEM_14_DIRECT,
        "version": PROMPT_VERSION_14,
    },
}
MODEL_ARMS = {
    "ext15_qwen14b_q4_p13": "p13_rationale",
    "ext15_qwen14b_q4_p14": "p14_direct",
}
COMPARATORS = ("schema_only", "flag_nothing")
PAIR_BASELINES = ("schema_only", "rules_literal", "flag_length")
RATIOS = (Fraction(1, 5), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(3), Fraction(5))
RATIO_KEYS = {ratio: f"ratio_{str(float(ratio)).rstrip('0').rstrip('.')}" for ratio in RATIOS}
RATIO_LABELS = {RATIO_KEYS[Fraction(1, 5)]: "enforce", RATIO_KEYS[Fraction(5)]: "audit"}
TESTS = 2 * len(COMPARATORS) * len(RATIOS) + len(MODEL_ARMS)
LEVEL = 1 - ALPHA / TESTS
BOOTSTRAP_SEED = 15011
SIGN_FLIP_SEED = 15011
SIGN_FLIPS = 10000
REGISTERED_DECODING: dict[str, Any] = {
    "max_tokens": 200,
    "n_ctx": 4096,
    "n_gpu_layers": 0,
    "n_threads_batch": 3,
    "sampler_seed": 0,
    "temperature": 0.0,
    "threads": 3,
}
REGISTERED_RUNTIME = {
    "cpu_mode": "cpu_only_n_gpu_layers_0",
    "llama_cpp_python": "0.3.38",
    "niceness": 10,
}
DECODING_METADATA_KEYS = {"prefix_cache", "response_schema_sha256"}
MODEL_LOAD_SESSION_KEYS = {"model_load_cpu_seconds", "model_load_wall_seconds"}
SESSION_REQUIRED_KEYS = {
    "completion_tokens",
    "cpu_seconds",
    "decoding",
    "end_task_index_exclusive",
    "ended_utc",
    "first_task_id",
    "frame_sha256",
    "git_head_end",
    "git_head_start",
    "git_tree_dirty_end",
    "git_tree_dirty_start",
    "host",
    "last_task_id",
    "model_file_sha256",
    "niceness",
    "peak_rss_mb",
    "prompt_tokens",
    "runtime",
    "start_task_index",
    "started_utc",
    "tasks",
    "threads",
    "wall_seconds",
}
HOST_REQUIRED_KEYS = {"cpu", "logical_cpus", "machine", "node_sha256_12", "python", "system"}
EFFORT_REQUIRED_KEYS = {
    "completion_tokens",
    "cpu_seconds",
    "gpu",
    "model_load_cpu_seconds",
    "model_load_wall_seconds",
    "peak_rss_mb",
    "prompt_tokens",
    "sessions",
    "unlogged_rows",
    "usd",
    "wall_seconds",
}
LEGACY_ROUND26_SESSION_KEYS = SESSION_REQUIRED_KEYS
LEGACY_ROUND26_EFFORT_KEYS = EFFORT_REQUIRED_KEYS - MODEL_LOAD_SESSION_KEYS
COMPLETION_ROW_KEYS = {"completion", "task_id"}
ROUND26_DEMOTED_ARTIFACT_SHA256 = {
    "ext15_qwen14b_q4_p13": {
        "completions.jsonl": "9c6db7f589e5c0c1d98ddaf92741b9940f4a01c2e2aa8b84321e0d3de88e37cb",
        "manifest.json": "d5d3a5aa5e71cb80af6f335eed2ee02cbf324fb76d6c0a9b996058ee355ad513",
        "sessions.jsonl": "43c5068db6cfbca4ad998a7b725dcf170c52b52c917b5ebb2075c7b7c32cf4eb",
    },
    "ext15_qwen14b_q4_p14": {
        "completions.jsonl": "27e00282161cc4480ba4c7c263bc9999e745fc5e30309d9c568f8ec7b8f4b42d",
        "manifest.json": "ccda282692dda3215c64c53bbf4960942ea6304ec96359572a9828e874e2b741",
        "sessions.jsonl": "f7034c4b132c471bfc80f095b262732fd8ef58dd67fb0c99fe7c465210cb45c0",
    },
}
ROUND26_EVIDENCE_STATUS = "post_hoc_descriptive_non_registered"
ROUND26_DEMOTION = {
    "status": ROUND26_EVIDENCE_STATUS,
    "registered_protocol_1_5_evidence": False,
    "reason": (
        "the decode harness set n_threads=3 but omitted n_threads_batch; in pinned "
        "llama-cpp-python 0.3.38 the batch/prompt-processing value defaulted to the "
        "host CPU count, 8 on the recorded VM. Protocol 1.5 froze 3 threads, so the "
        "actual mixed configuration was generation n_threads=3 and batch "
        "n_threads_batch=8."
    ),
    "consequence": (
        "because the outputs exist and the frozen stopping rule allowed exactly one "
        "decode per prompt, these outputs cannot license registered or confirmatory "
        "protocol-1.5 H15/H16 evidence. They are retained only as post-hoc "
        "descriptive non-registered evidence under the mixed thread configuration."
    ),
    "artifact_self_label_note": (
        "the preserved manifests still contain their original self-written "
        "evidence_role value because evidence bytes are not altered; that self-label "
        "is superseded by this demotion"
    ),
    "effort_limitations": [
        (
            "recorded wall/CPU clocks start after model construction returns and therefore "
            "omit model load"
        ),
        "CPU figures include the unintended 8-thread batch/prompt-processing configuration",
        (
            "the missing model-load effort and the batch-thread distortion cannot be "
            "repaired after the fact; no corrected effort is estimated"
        ),
    ],
}
PREFIX_CACHE_METADATA = "llama.cpp reuses the longest common prompt prefix, in task order"
UTC_Z_SECONDS_SHAPE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
REGISTERED_FRAME_HASHES = {
    "dropped": "2bcf8786715d1efddf998bfdf6a866610cd23cf5a58a42e1f18402e465e626ad",
    "items": "f576e4f8e69f3cda2f85bee91a654ec4c4fed4825f3499dc3bf14ac9745ed766",
    "traces": "b62127f9477cc943ebdbb53f235e4d26190a2cc39beaa89f728a3683037e0c87",
}
REGISTERED_SOURCE_MANIFEST_SHA256 = (
    "ef91abc882cb3af73ac16689d6235ccadf3994a3dfd7ed63b5483e8c85023bdf"
)
DECODE_TASKS_SHA256 = "5d54abe381b0f8504853b89fc895df1d066e15dff93bc76375ef6114a6333b23"
H16_PRIMARY_SUBSET_SHA256 = "b8505301fe9ddb40f298aae33927e334a7a6b654842723403134973e2abf413e"
HOSTED_REPRODUCTION_THREADS = 4
REGISTERED_EVIDENCE_ROLE = "registered_vm"
HOSTED_EVIDENCE_ROLE = "descriptive_hosted_reproduction"
AUDIT_SEED = 15101
AUDIT_ROWS = 50
