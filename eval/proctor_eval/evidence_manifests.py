"""Exact evidence-manifest container schemas for governed public admission lanes.

The schemas here are container/type admission, not semantic model pinning.  A
manifest can satisfy every schema and still be refused because it names the
wrong model, prompt, seed, task order or digest.  Conversely, a foreign key or
JSON type confusion is refused before any of those semantic bindings are read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from proctor_eval.evidence import strict_jsonl_file
from proctor_eval.strict_json import strict_json_value_equal, validate_json_schema

STRING_OR_NULL = ("string", "null")

MODEL_SCHEMA = {
    "file": "string",
    "file_sha256": "string",
    "repo": "string",
    "revision": "string",
}
HOST4_SCHEMA = {
    "cpu": "string",
    "logical_cpus": "int",
    "machine": "string",
    "python": "string",
}
HOST6_SCHEMA = {
    **HOST4_SCHEMA,
    "node_sha256_12": "string",
    "system": "string",
}
RUN_SCHEMA = {
    "github_repository": STRING_OR_NULL,
    "github_run_attempt": STRING_OR_NULL,
    "github_run_id": STRING_OR_NULL,
    "github_sha": STRING_OR_NULL,
    "github_workflow": STRING_OR_NULL,
    "imageos": STRING_OR_NULL,
    "imageversion": STRING_OR_NULL,
    "runner_arch": STRING_OR_NULL,
    "runner_os": STRING_OR_NULL,
}
FRAME13_SCHEMA = {"items": "string", "traces": "string"}
FRAME15_SCHEMA = {"dropped": "string", "items": "string", "traces": "string"}
PROMPT_SCHEMA = {"system_sha256": "string", "version": "string"}
PROMPT_ID_SCHEMA = {"id": "string", "system_sha256": "string", "version": "string"}
RUNTIME_LLAMA_SCHEMA = {"llama_cpp_python": "string"}
RUNTIME15_SCHEMA = {"cpu_mode": "string", "llama_cpp_python": "string", "niceness": "int"}
RECONCILIATION_SCHEMA = {
    "completion_rows": "int",
    "out_of_range_session_indices": ["int"],
    "overlapping_session_indices": ["int"],
    "session_tasks_logged": "int",
    "sessions": "int",
    "status": "string",
    "unknown_session_start_indices": ["int"],
    "unlogged_positions": ["int"],
    "unlogged_rows": "int",
    "unlogged_task_ids": ["string"],
}

PROTOCOL11_MANIFEST_SCHEMA = {
    "arm": "string",
    "completions_sha256": "string",
    "data_seed": "int",
    "decoding": {
        "json_object": "bool",
        "max_tokens": "int",
        "n_ctx": "int",
        "sampler_seed": "int",
        "temperature": "float",
    },
    "effort": {
        "completion_tokens": "int",
        "cpu_seconds": "float",
        "gpu": "null",
        "peak_rss_mb": "float",
        "prompt_tokens": "int",
        "threads": "int",
        "usd": "int",
        "wall_seconds": "float",
    },
    "host": HOST4_SCHEMA,
    "model": MODEL_SCHEMA,
    "n": "int",
    "per_recipe": "int",
    "protocol": "string",
    "runtime": RUNTIME_LLAMA_SCHEMA,
}

PROTOCOL12_MANIFEST_SCHEMA = {
    "arm": "string",
    "completions_sha256": "string",
    "data_seed": "int",
    "decoding": {
        "max_tokens": "int",
        "n_ctx": "int",
        "prefix_cache": "string",
        "response_schema_sha256": "string",
        "sampler_seed": "int",
        "temperature": "float",
    },
    "effort": {
        "completion_tokens": "int",
        "cpu_seconds": "float",
        "gpu": "null",
        "peak_rss_mb": "float",
        "prompt_tokens": "int",
        "sessions": "int",
        "threads": "int",
        "usd": "int",
        "wall_seconds": "float",
    },
    "host": HOST4_SCHEMA,
    "model": MODEL_SCHEMA,
    "n": "int",
    "per_recipe": "int",
    "prompt": PROMPT_SCHEMA,
    "protocol": "string",
    "recipes": "string",
    "runtime": RUNTIME_LLAMA_SCHEMA,
}
PROTOCOL12_SESSION_SCHEMA = {
    "completion_tokens": "int",
    "cpu_seconds": "float",
    "peak_rss_mb": "float",
    "prompt_tokens": "int",
    "tasks": "int",
    "wall_seconds": "float",
}

EXTERNAL13_SESSION_LOG_SCHEMA = {
    "completion_tokens": "int",
    "cpu_seconds": "float",
    "ended_utc": "string",
    "frame_sha256": FRAME13_SCHEMA,
    "git_head": "string",
    "git_tree_dirty": "bool",
    "host": HOST6_SCHEMA,
    "peak_rss_mb": "float",
    "prompt_tokens": "int",
    "started_utc": "string",
    "tasks": "int",
    "threads": "int",
    "wall_seconds": "float",
}
EXTERNAL13_SESSION_MANIFEST_SCHEMA = {
    "ended_utc": "string",
    "git_head": "string",
    "git_tree_dirty": "bool",
    "host": HOST6_SCHEMA,
    "started_utc": "string",
    "tasks": "int",
    "threads": "int",
}
EXTERNAL13_MANIFEST_SCHEMA = {
    "arm": "string",
    "completions_sha256": "string",
    "decoding": {
        "max_tokens": "int",
        "n_ctx": "int",
        "prefix_cache": "string",
        "response_schema_sha256": "string",
        "sampler_seed": "int",
        "temperature": "float",
    },
    "effort": {
        "completion_tokens": "int",
        "cpu_seconds": "float",
        "gpu": "null",
        "peak_rss_mb": "float",
        "prompt_tokens": "int",
        "sessions": "int",
        "usd": "int",
        "wall_seconds": "float",
    },
    "frame_sha256": FRAME13_SCHEMA,
    "model": MODEL_SCHEMA,
    "n": "int",
    "prompt": PROMPT_SCHEMA,
    "protocol": "string",
    "run": RUN_SCHEMA,
    "runtime": RUNTIME_LLAMA_SCHEMA,
    "sessions": [EXTERNAL13_SESSION_MANIFEST_SCHEMA],
    "split": "string",
    "task_list_sha256": "string",
}

EXTERNAL14_EFFORT_SCHEMA = {
    "completion_tokens": "int",
    "cpu_seconds": "float",
    "gpu": "null",
    "peak_rss_mb": "float",
    "prompt_tokens": "int",
    "sessions": "int",
    "unlogged_rows": "int",
    "usd": "int",
    "wall_seconds": "float",
}
EXTERNAL14_DECODING_SCHEMA = {
    "max_tokens": "int",
    "n_ctx": "int",
    "prefix_cache": "string",
    "response_schema_sha256": "string",
    "sampler_seed": "int",
    "temperature": "float",
    "threads": "int",
}
EXTERNAL14_SESSION_DECODING_SCHEMA = {
    "max_tokens": "int",
    "n_ctx": "int",
    "sampler_seed": "int",
    "temperature": "float",
    "threads": "int",
}
EXTERNAL14_MANIFEST_SCHEMA: Any = {
    "arm": "string",
    "completions_sha256": "string",
    "decoding": EXTERNAL14_DECODING_SCHEMA,
    "effort": EXTERNAL14_EFFORT_SCHEMA,
    "effort_reconciliation": RECONCILIATION_SCHEMA,
    "evidence_role": "string",
    "frame_sha256": FRAME13_SCHEMA,
    "model": MODEL_SCHEMA,
    "model_file_sha256": "string",
    "n": "int",
    "prompt": PROMPT_ID_SCHEMA,
    "protocol": "string",
    "run": RUN_SCHEMA,
    "runtime": RUNTIME_LLAMA_SCHEMA,
    # Session objects are historically heterogeneous; validate them by union below.
    "sessions": "array",
    "split": "string",
    "task_list_sha256": "string",
}
EXTERNAL14_LEGACY_SESSION_SCHEMA = {
    "completion_tokens": "int",
    "cpu_seconds": "float",
    "ended_utc": "string",
    "frame_sha256": FRAME13_SCHEMA,
    "git_head": "string",
    "git_tree_dirty": "bool",
    "host": HOST6_SCHEMA,
    "peak_rss_mb": "float",
    "prompt_tokens": "int",
    "started_utc": "string",
    "tasks": "int",
    "threads": "int",
    "wall_seconds": "float",
}
EXTERNAL14_LEGACY_NICENESS_SESSION_SCHEMA = {
    **EXTERNAL14_LEGACY_SESSION_SCHEMA,
    "niceness": "int",
}
EXTERNAL14_MODERN_SESSION_SCHEMA = {
    **EXTERNAL14_LEGACY_NICENESS_SESSION_SCHEMA,
    "decoding": EXTERNAL14_SESSION_DECODING_SCHEMA,
    "end_task_index_exclusive": "int",
    "first_task_id": STRING_OR_NULL,
    "git_head_end": "string",
    "git_head_start": "string",
    "git_tree_dirty_end": "bool",
    "git_tree_dirty_start": "bool",
    "last_task_id": STRING_OR_NULL,
    "model_file_sha256": "string",
    "start_task_index": "int",
}
# The manifest's embedded session objects are evidence at the same governed depth as
# sessions.jsonl.  The union is explicit and versioned; it is not an open `array` escape.
EXTERNAL14_MANIFEST_SCHEMA["sessions"] = [
    (
        EXTERNAL14_LEGACY_SESSION_SCHEMA,
        EXTERNAL14_LEGACY_NICENESS_SESSION_SCHEMA,
        EXTERNAL14_MODERN_SESSION_SCHEMA,
    )
]

EXTERNAL15_MANIFEST_SCHEMA: Any = {
    "arm": "string",
    "completions_sha256": "string",
    "decode_task_list_sha256": "string",
    "decoding": {
        "max_tokens": "int",
        "n_ctx": "int",
        "n_gpu_layers": "int",
        "prefix_cache": "string",
        "response_schema_sha256": "string",
        "sampler_seed": "int",
        "temperature": "float",
        "threads": "int",
    },
    "effort": EXTERNAL14_EFFORT_SCHEMA,
    "effort_reconciliation": RECONCILIATION_SCHEMA,
    "evidence_role": "string",
    "frame_sha256": FRAME15_SCHEMA,
    "model": MODEL_SCHEMA,
    "model_file_sha256": "string",
    "n": "int",
    "prompt": PROMPT_ID_SCHEMA,
    "protocol": "string",
    "run": RUN_SCHEMA,
    "runtime": RUNTIME15_SCHEMA,
    "sessions": "array",
    "source_manifest_sha256": "string",
    "split": "string",
    "task_list_sha256": "string",
}
EXTERNAL15_SESSION_SCHEMA: Any = {
    "completion_tokens": "int",
    "cpu_seconds": "float",
    "decoding": {
        "max_tokens": "int",
        "n_ctx": "int",
        "n_gpu_layers": "int",
        "sampler_seed": "int",
        "temperature": "float",
        "threads": "int",
    },
    "end_task_index_exclusive": "int",
    "ended_utc": "string",
    "first_task_id": STRING_OR_NULL,
    "frame_sha256": FRAME15_SCHEMA,
    "git_head_end": "string",
    "git_head_start": "string",
    "git_tree_dirty_end": "bool",
    "git_tree_dirty_start": "bool",
    "host": HOST6_SCHEMA,
    "last_task_id": STRING_OR_NULL,
    "model_file_sha256": "string",
    "niceness": "int",
    "peak_rss_mb": "float",
    "prompt_tokens": "int",
    "runtime": RUNTIME15_SCHEMA,
    "start_task_index": "int",
    "started_utc": "string",
    "tasks": "int",
    "threads": "int",
    "wall_seconds": "float",
}
EXTERNAL15_MANIFEST_SCHEMA["sessions"] = [EXTERNAL15_SESSION_SCHEMA]

EXTERNAL15_EFFORT_REGISTERED_SCHEMA = {
    **EXTERNAL14_EFFORT_SCHEMA,
    "model_load_cpu_seconds": "float",
    "model_load_wall_seconds": "float",
}
EXTERNAL15_MANIFEST_REGISTERED_SCHEMA: Any = {
    **EXTERNAL15_MANIFEST_SCHEMA,
    "decoding": {
        **EXTERNAL15_MANIFEST_SCHEMA["decoding"],
        "n_threads_batch": "int",
    },
    "effort": EXTERNAL15_EFFORT_REGISTERED_SCHEMA,
}
EXTERNAL15_SESSION_REGISTERED_SCHEMA: Any = {
    **EXTERNAL15_SESSION_SCHEMA,
    "decoding": {
        **EXTERNAL15_SESSION_SCHEMA["decoding"],
        "n_threads_batch": "int",
    },
    "model_load_cpu_seconds": "float",
    "model_load_wall_seconds": "float",
}
EXTERNAL15_MANIFEST_REGISTERED_SCHEMA["sessions"] = [EXTERNAL15_SESSION_REGISTERED_SCHEMA]


def exact_schema_errors(value: Any, schema: Any, label: str) -> list[str]:
    """Schema errors with a stable evidence label; empty means exact admission shape."""
    return [f"{label}: {error}" for error in validate_json_schema(value, schema, label)]


def exact_sessions_file(folder: Path, schema: Any, label: str) -> tuple[list[Any], list[str]]:
    """Read and exactly validate the canonical session log beside a manifest."""
    path = folder / "sessions.jsonl"
    try:
        rows = strict_jsonl_file(path, str(path))
    except ValueError as exc:
        return [], [f"{label}: sessions.jsonl is absent or not strict exact JSONL: {exc}"]
    errors: list[str] = []
    for index, row in enumerate(rows, 1):
        errors.extend(exact_schema_errors(row, schema, f"{label} session {index}"))
    return rows, errors


def validate_protocol12_sessions(folder: Path, label: str) -> list[str]:
    rows, errors = exact_sessions_file(folder, PROTOCOL12_SESSION_SCHEMA, label)
    if not rows and not errors:
        errors.append(f"{label}: sessions.jsonl has no session rows")
    return errors


def validate_external13_sessions(folder: Path, manifest: dict[str, Any], label: str) -> list[str]:
    rows, errors = exact_sessions_file(folder, EXTERNAL13_SESSION_LOG_SCHEMA, label)
    if errors:
        return errors
    projection = [
        {key: row[key] for key in EXTERNAL13_SESSION_MANIFEST_SCHEMA}
        for row in rows
        if type(row) is dict
    ]
    if not strict_json_value_equal(projection, manifest.get("sessions")):
        errors.append(f"{label}: manifest sessions are not the exact session-log projection")
    if not rows:
        errors.append(f"{label}: sessions.jsonl has no session rows")
    return errors


def validate_external14_sessions(folder: Path, manifest: dict[str, Any], label: str) -> list[str]:
    path = folder / "sessions.jsonl"
    try:
        rows = strict_jsonl_file(path, str(path))
    except ValueError as exc:
        return [f"{label}: sessions.jsonl is absent or not strict exact JSONL: {exc}"]
    variants = (
        EXTERNAL14_LEGACY_SESSION_SCHEMA,
        EXTERNAL14_LEGACY_NICENESS_SESSION_SCHEMA,
        EXTERNAL14_MODERN_SESSION_SCHEMA,
    )
    errors: list[str] = []
    for index, row in enumerate(rows, 1):
        if not any(
            not validate_json_schema(row, schema, f"{label} session {index}") for schema in variants
        ):
            errors.append(
                f"{label} session {index}: does not exactly match a registered session shape"
            )
    if not strict_json_value_equal(rows, manifest.get("sessions")):
        errors.append(f"{label}: manifest sessions differ from sessions.jsonl")
    if not rows:
        errors.append(f"{label}: sessions.jsonl has no session rows")
    return errors


def validate_external15_sessions(
    folder: Path,
    manifest: dict[str, Any],
    label: str,
    session_schema: Any = EXTERNAL15_SESSION_SCHEMA,
) -> list[str]:
    rows, errors = exact_sessions_file(folder, session_schema, label)
    if errors:
        return errors
    if not strict_json_value_equal(rows, manifest.get("sessions")):
        errors.append(f"{label}: manifest sessions differ from sessions.jsonl")
    if not rows:
        errors.append(f"{label}: sessions.jsonl has no session rows")
    return errors
