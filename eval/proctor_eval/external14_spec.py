"""Registered constants for protocol 1.4, shared by its scorer modules."""

from __future__ import annotations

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

PROTOCOL = "1.4.0"
EVIDENCE = ROOT / "evidence" / "external14"
EVIDENCE_13 = ROOT / "evidence" / "external13"
CARD = ROOT / "EXTERNAL14_CARD.json"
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
    "ext14_qwen14b_q4_p13": "p13_rationale",
    "ext14_qwen14b_q4_p14": "p14_direct",
}
COMPARATORS = ("schema_only", "flag_nothing")
# Eight H13 comparisons (two prompts x two profiles x two fixed comparators) plus two H14
# pair controls, one per prompt.
TESTS = 8 + len(MODEL_ARMS)
LEVEL = 1 - ALPHA / TESTS
EXPECTED_TASK_LIST_SHA256 = "4e7108dc19219e8eb76247ebdef5d91fdc8fbbd8c5c91cb46e716302dc05fba5"

REGISTERED_DECODING: dict[str, Any] = {
    "max_tokens": 200,
    "n_ctx": 4096,
    "sampler_seed": 0,
    "temperature": 0.0,
    "threads": 3,
}
HOSTED_REPRODUCTION_THREADS = 4
REGISTERED_EVIDENCE_ROLE = "registered_vm"
HOSTED_EVIDENCE_ROLE = "descriptive_hosted_reproduction"
HOSTED_ARCHIVE_NAME = "hosted_run_47540116665_unadmitted"
HOSTED_ARCHIVE_RUN_ID = 47540116665
HOSTED_ARCHIVE_TRIGGER_COMMIT = "f5130bc5d9902ec9dae2cc4c18369efccc20aeab"
HOSTED_BINDING_CORRECTION_COMMIT = "2eb5727522367579bd62cf907eab37523e7d0e80"
HOSTED_ARCHIVE_ZIPS = {
    "ext14_qwen14b_q4_p13": "p13-hosted.zip",
    "ext14_qwen14b_q4_p14": "p14-hosted.zip",
}
BLIND_VERSION = "external14-blind-v1"
# Corrective provenance for the checkpointed p13 decode, recorded post hoc on 2026-12-05.
# The first closed legacy session started at row 1. Rows 37-40 were written by a session that
# never closed; the resumed legacy process started at row 41. Indices here are zero-based.
LEGACY_SESSION_STARTS = {"ext14_qwen14b_q4_p13": {0: 0, 1: 40}}
