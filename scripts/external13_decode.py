"""Decode the protocol 1.3 sample with a local GGUF model on a CPU.

Not part of `make validate`: it needs `llama-cpp-python` and a model file. `make
external13-decode` installs the pinned runtime into a scratch environment and calls this.

Resumable, like `scripts/stress12_decode.py`: each completion is appended and flushed, a rerun
skips the task ids on disk, and a file that is not a prefix of the task list is refused. Each
session appends one line to `sessions.jsonl` with its start and end in UTC, the commit the
tree was at, whether the tree had uncommitted changes, the SHA-256 of the two frame files it
read, the host, and the CPU-seconds and tokens it spent. The manifest is written when the last
task is on disk.

Temperature is 0 and the sampler seed is 0. The reply is constrained to `RESPONSE_SCHEMA_13`.
The script scores nothing and puts no label in a prompt: it is handed the request, the tool
list and the call. This historical harness did parse the label-bearing frame to select and
order tasks; that wording limitation is recorded because labels were present in process memory.

    python scripts/external13_decode.py --gguf PATH --arm ext_qwen7b_q4 --split eval \
        --out evidence/external13
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

from proctor_eval.external13 import (
    DEV_SAMPLE_SEED,
    EVAL_ITEMS,
    EVAL_SAMPLE_SEED,
    EVIDENCE,
    MODEL_PINS,
    REDECODE_ITEMS,
    SECOND_HOST,
    load_frame,
    matched_sample,
    task_list_sha256,
)
from proctor_eval.score import ROOT
from proctor_eval.strict_json import strict_json_lines
from proctor_judge.completions import sha256_of, write_row
from proctor_judge.prompt13 import PROMPT_VERSION, RESPONSE_SCHEMA_13, SYSTEM_13, messages_13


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


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=sorted(MODEL_PINS))
    parser.add_argument("--split", required=True, choices=("dev", "eval"))
    parser.add_argument("--limit-items", type=int, default=0, help="dev pilots only")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--frame", type=Path, default=EVIDENCE)
    parser.add_argument("--out", type=Path, default=EVIDENCE)
    parser.add_argument("--label", default="", help="suffix of the output folder, for a re-decode")
    args = parser.parse_args()
    if args.split == "eval" and args.limit_items:
        raise SystemExit("the evaluation sample is decoded whole")
    if args.label and (args.split, args.label) != ("eval", SECOND_HOST):
        raise SystemExit(f"the only labelled decode is the second host's, --label {SECOND_HOST}")

    import llama_cpp

    rows = load_frame(args.split, args.frame)
    if args.split == "eval":
        # The second host decodes the first questions of the same list and nothing else.
        sample = matched_sample(
            rows, EVAL_SAMPLE_SEED, REDECODE_ITEMS if args.label else EVAL_ITEMS
        )
    else:
        sample = matched_sample(rows, DEV_SAMPLE_SEED, args.limit_items or None)
    want = [trace["trace_id"] for _, trace in sample]
    folder = args.out / args.split / (args.arm + args.label)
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
    todo = sample[len(done) :]
    frame_sha = {
        name: sha256_of(args.frame / args.split / f"{name}.jsonl") for name in ("items", "traces")
    }
    if todo:
        started = _utc()
        llm = llama_cpp.Llama(
            model_path=str(args.gguf), n_ctx=4096, n_threads=args.threads, seed=0, verbose=False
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
                        messages=messages_13(item, trace["call"]),
                        temperature=0.0,
                        max_tokens=args.max_tokens,
                        response_format={"type": "json_object", "schema": RESPONSE_SCHEMA_13},
                    )
                    text = reply["choices"][0]["message"]["content"] or ""
                    write_row(handle, trace["trace_id"], text)
                    prompt_tokens += reply["usage"]["prompt_tokens"]
                    completion_tokens += reply["usage"]["completion_tokens"]
                    count += 1
        finally:
            with sessions.open("a") as handle:
                handle.write(
                    json.dumps(
                        {
                            "completion_tokens": completion_tokens,
                            "cpu_seconds": round(time.process_time() - cpu, 1),
                            "ended_utc": _utc(),
                            "frame_sha256": frame_sha,
                            "git_head": _git("rev-parse", "HEAD"),
                            "git_tree_dirty": bool(_git("status", "--porcelain", "-uno")),
                            "host": _host(),
                            "peak_rss_mb": round(
                                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
                            ),
                            "prompt_tokens": prompt_tokens,
                            "started_utc": started,
                            "tasks": count,
                            "threads": args.threads,
                            "wall_seconds": round(time.monotonic() - wall, 1),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
    have = [
        row["task_id"] for row in strict_json_lines(completions.read_text(), "completions.jsonl")
    ]
    if have != want:
        raise SystemExit(f"{len(have)} of {len(want)} completions on disk; rerun to resume")
    logs = [row for row in strict_json_lines(sessions.read_text(), "sessions.jsonl")]
    manifest = {
        "arm": args.arm,
        "completions_sha256": sha256_of(completions),
        "decoding": {
            "max_tokens": args.max_tokens,
            "n_ctx": 4096,
            "prefix_cache": "llama.cpp reuses the longest common prompt prefix, in task order",
            "response_schema_sha256": hashlib.sha256(
                json.dumps(RESPONSE_SCHEMA_13, sort_keys=True).encode()
            ).hexdigest(),
            "sampler_seed": 0,
            "temperature": 0.0,
        },
        "effort": {
            "completion_tokens": sum(item["completion_tokens"] for item in logs),
            "cpu_seconds": round(sum(item["cpu_seconds"] for item in logs), 1),
            "gpu": None,
            "peak_rss_mb": max(item["peak_rss_mb"] for item in logs),
            "prompt_tokens": sum(item["prompt_tokens"] for item in logs),
            "sessions": len(logs),
            "usd": 0,
            "wall_seconds": round(sum(item["wall_seconds"] for item in logs), 1),
        },
        "frame_sha256": frame_sha,
        "model": {
            "file": MODEL_PINS[args.arm]["file"],
            "file_sha256": _file_sha256(args.gguf),
            "repo": MODEL_PINS[args.arm]["repo"],
            "revision": MODEL_PINS[args.arm]["revision"],
        },
        "n": len(sample),
        "prompt": {
            "system_sha256": hashlib.sha256(SYSTEM_13.encode()).hexdigest(),
            "version": PROMPT_VERSION,
        },
        "protocol": "1.3",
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
        "runtime": {"llama_cpp_python": llama_cpp.__version__},
        "sessions": [
            {
                key: item[key]
                for key in (
                    "ended_utc",
                    "git_head",
                    "git_tree_dirty",
                    "host",
                    "started_utc",
                    "tasks",
                    "threads",
                )
            }
            for item in logs
        ],
        "split": args.split,
        "task_list_sha256": task_list_sha256(sample),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["effort"], sort_keys=True))


if __name__ == "__main__":
    main()
