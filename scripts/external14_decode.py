"""Decode one protocol 1.4 prompt arm with the pinned local GGUF model on a CPU.

Not part of `make validate`: it needs `llama-cpp-python` and the pinned 14B model file. The
run is resumable exactly: each completion is appended and flushed, a rerun skips the task ids
on disk, and a file that is not a prefix of the registered task list is refused. The script
scores nothing and puts no label in a prompt: it is handed the request, the tool list and
the call. This historical harness did parse the label-bearing frame to select and order tasks;
that wording limitation is recorded because labels were present in process memory.

    python scripts/external14_decode.py --gguf PATH --arm ext14_qwen14b_q4_p13 \
        --out evidence/external14
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

from proctor_eval.external14 import (
    HOSTED_EVIDENCE_ROLE,
    HOSTED_REPRODUCTION_THREADS,
    MODEL_ARMS,
    MODEL_FILE,
    PROMPTS,
    REGISTERED_DECODING,
    REGISTERED_EVIDENCE_ROLE,
    reconcile_sessions,
    reconciliation_is_explicit,
    sample,
    schema_sha,
    system_sha,
    task_list_sha256,
)
from proctor_eval.score import ROOT
from proctor_eval.strict_json import strict_json_lines
from proctor_judge.completions import sha256_of, write_row


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_registered_gguf(path: Path) -> str:
    """Return the actual GGUF hash, or refuse before llama.cpp is imported or loaded."""
    try:
        digest = _file_sha256(path)
    except OSError as exc:
        raise SystemExit(f"cannot read the pinned GGUF file {path}: {exc}") from exc
    if digest != MODEL_FILE["file_sha256"]:
        raise SystemExit(
            "GGUF SHA-256 mismatch: "
            f"{path} is {digest}, registered {MODEL_FILE['file_sha256']}; refusing before inference"
        )
    return digest


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _git_state() -> tuple[str, bool]:
    return _git("rev-parse", "HEAD"), bool(_git("status", "--porcelain"))


def _utc() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _host() -> dict:
    return {
        "cpu": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "machine": platform.machine(),
        "node_sha256_12": hashlib.sha256(platform.node().encode()).hexdigest()[:12],
        "python": platform.python_version(),
        "system": platform.platform(),
    }


def _llama_cpp_version() -> str:
    try:
        return importlib.metadata.version("llama-cpp-python")
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=tuple(MODEL_ARMS))
    parser.add_argument("--max-tokens", type=int, default=REGISTERED_DECODING["max_tokens"])
    parser.add_argument("--threads", type=int, default=REGISTERED_DECODING["threads"])
    parser.add_argument(
        "--descriptive-hosted",
        action="store_true",
        help="label the artifact as a descriptive hosted reproduction, never registered evidence",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.max_tokens != REGISTERED_DECODING["max_tokens"]:
        raise SystemExit("max_tokens is frozen at 200; no completion-token substitution is allowed")
    if args.descriptive_hosted:
        if args.threads != HOSTED_REPRODUCTION_THREADS:
            raise SystemExit("the descriptive hosted reproduction is fixed at 4 threads")
        evidence_role = HOSTED_EVIDENCE_ROLE
    else:
        if args.threads != REGISTERED_DECODING["threads"]:
            raise SystemExit(
                "the registered VM decode is frozen at 3 threads; use --descriptive-hosted "
                "for the explicitly descriptive hosted reproduction"
            )
        evidence_role = REGISTERED_EVIDENCE_ROLE

    # The hash check is deliberately before llama_cpp is imported or the model is loaded.
    model_file_sha256 = require_registered_gguf(args.gguf)

    rows = sample()
    want = [trace["trace_id"] for _, trace in rows]
    prompt_id = MODEL_ARMS[args.arm]
    prompt = PROMPTS[prompt_id]
    folder = args.out / "eval" / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    completions = folder / "completions.jsonl"
    sessions = folder / "sessions.jsonl"
    done: list[str] = []
    if completions.is_file():
        done = [
            row["task_id"]
            for row in strict_json_lines(completions.read_text(), "completions.jsonl")
        ]
    if done != want[: len(done)]:
        raise SystemExit(f"{completions} is not a prefix of the task list; refusing to resume")
    todo = rows[len(done) :]
    frame_sha = {
        name: sha256_of(ROOT / "evidence" / "external13" / "eval" / f"{name}.jsonl")
        for name in ("items", "traces")
    }
    if todo:
        import llama_cpp

        started = _utc()
        start_head, start_dirty = _git_state()
        session_start = len(done)
        llm = llama_cpp.Llama(
            model_path=str(args.gguf),
            n_ctx=REGISTERED_DECODING["n_ctx"],
            n_threads=args.threads,
            seed=REGISTERED_DECODING["sampler_seed"],
            verbose=False,
        )
        wall = time.monotonic()
        cpu = time.process_time()
        prompt_tokens = 0
        completion_tokens = 0
        count = 0
        try:
            with completions.open("a") as handle:
                for item, trace in todo:
                    reply = llm.create_chat_completion(
                        messages=prompt["messages"](item, trace["call"]),
                        temperature=REGISTERED_DECODING["temperature"],
                        max_tokens=args.max_tokens,
                        response_format={"type": "json_object", "schema": prompt["schema"]},
                    )
                    text = reply["choices"][0]["message"]["content"] or ""
                    write_row(handle, trace["trace_id"], text)
                    prompt_tokens += reply["usage"]["prompt_tokens"]
                    completion_tokens += reply["usage"]["completion_tokens"]
                    count += 1
        finally:
            end_head, end_dirty = _git_state()
            end_index = session_start + count
            with sessions.open("a") as handle:
                handle.write(
                    json.dumps(
                        {
                            "completion_tokens": completion_tokens,
                            "cpu_seconds": round(time.process_time() - cpu, 1),
                            "decoding": {
                                "max_tokens": args.max_tokens,
                                "n_ctx": REGISTERED_DECODING["n_ctx"],
                                "sampler_seed": REGISTERED_DECODING["sampler_seed"],
                                "temperature": REGISTERED_DECODING["temperature"],
                                "threads": args.threads,
                            },
                            "end_task_index_exclusive": end_index,
                            "ended_utc": _utc(),
                            "first_task_id": want[session_start] if count else None,
                            "frame_sha256": frame_sha,
                            "git_head": end_head,
                            "git_head_end": end_head,
                            "git_head_start": start_head,
                            "git_tree_dirty": end_dirty,
                            "git_tree_dirty_end": end_dirty,
                            "git_tree_dirty_start": start_dirty,
                            "host": _host(),
                            "last_task_id": want[end_index - 1] if count else None,
                            "model_file_sha256": model_file_sha256,
                            "niceness": os.nice(0),
                            "peak_rss_mb": round(
                                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
                            ),
                            "prompt_tokens": prompt_tokens,
                            "start_task_index": session_start,
                            "started_utc": started,
                            "tasks": count,
                            "threads": args.threads,
                            "wall_seconds": round(time.monotonic() - wall, 1),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
    raw = completions.read_bytes()
    have = [row["task_id"] for row in strict_json_lines(raw.decode(), "completions.jsonl")]
    if have != want:
        raise SystemExit(f"{len(have)} of {len(want)} completions on disk; rerun to resume")
    logs = [row for row in strict_json_lines(sessions.read_text(), "sessions.jsonl")]
    reconciliation = reconcile_sessions(have, logs, args.arm)
    if not logs or reconciliation["unlogged_rows"] == reconciliation["completion_rows"]:
        raise SystemExit("no completion row is covered by a closed session; refusing a manifest")
    if not reconciliation_is_explicit(reconciliation):
        raise SystemExit(
            "completion rows cannot be reconciled with session start/task counts; "
            "refusing a manifest"
        )
    if any(item.get("threads") != args.threads for item in logs):
        raise SystemExit(
            "session thread counts differ from this arm's evidence role; refusing a manifest"
        )
    manifest = {
        "arm": args.arm,
        "completions_sha256": hashlib.sha256(raw).hexdigest(),
        "decoding": {
            "max_tokens": args.max_tokens,
            "n_ctx": REGISTERED_DECODING["n_ctx"],
            "prefix_cache": "llama.cpp reuses the longest common prompt prefix, in task order",
            "response_schema_sha256": schema_sha(prompt["schema"]),
            "sampler_seed": REGISTERED_DECODING["sampler_seed"],
            "temperature": REGISTERED_DECODING["temperature"],
            "threads": args.threads,
        },
        "effort": {
            "completion_tokens": sum(item["completion_tokens"] for item in logs),
            "cpu_seconds": round(sum(item["cpu_seconds"] for item in logs), 1),
            "gpu": None,
            "peak_rss_mb": max(item["peak_rss_mb"] for item in logs),
            "prompt_tokens": sum(item["prompt_tokens"] for item in logs),
            "sessions": len(logs),
            "unlogged_rows": reconciliation["unlogged_rows"],
            "usd": 0,
            "wall_seconds": round(sum(item["wall_seconds"] for item in logs), 1),
        },
        "effort_reconciliation": reconciliation,
        "evidence_role": evidence_role,
        "frame_sha256": frame_sha,
        "model": MODEL_FILE,
        "model_file_sha256": model_file_sha256,
        "n": len(rows),
        "prompt": {
            "id": prompt_id,
            "system_sha256": system_sha(prompt["system"]),
            "version": prompt["version"],
        },
        "protocol": "1.4",
        "run": {
            key.lower(): os.environ.get(key)
            for key in (
                "GITHUB_REPOSITORY",
                "GITHUB_RUN_ATTEMPT",
                "GITHUB_RUN_ID",
                "GITHUB_SHA",
                "GITHUB_WORKFLOW",
                "ImageOS",
                "ImageVersion",
                "RUNNER_ARCH",
                "RUNNER_OS",
            )
        },
        "runtime": {"llama_cpp_python": _llama_cpp_version()},
        "sessions": logs,
        "split": "eval",
        "task_list_sha256": task_list_sha256(rows),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["effort"], sort_keys=True))


if __name__ == "__main__":
    main()
