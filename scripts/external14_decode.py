"""Decode one protocol 1.4 prompt arm with the pinned local GGUF model on a CPU.

Not part of `make validate`: it needs `llama-cpp-python` and the pinned 14B model file. The
run is resumable exactly: each completion is appended and flushed, a rerun skips the task ids
on disk, and a file that is not a prefix of the registered task list is refused. The script
scores nothing and never reads a label: it is handed the request, the tool list and the call.

    python scripts/external14_decode.py --gguf PATH --arm ext14_qwen14b_q4_p13 \
        --out evidence/external14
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

from proctor_eval.external14 import (
    MODEL_ARMS,
    MODEL_FILE,
    PROMPTS,
    sample,
    schema_sha,
    system_sha,
    task_list_sha256,
)
from proctor_eval.score import ROOT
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
    parser.add_argument("--arm", required=True, choices=tuple(MODEL_ARMS))
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import llama_cpp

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
        done = [json.loads(line)["task_id"] for line in completions.read_text().splitlines()]
    if done != want[: len(done)]:
        raise SystemExit(f"{completions} is not a prefix of the task list; refusing to resume")
    todo = rows[len(done) :]
    frame_sha = {
        name: sha256_of(ROOT / "evidence" / "external13" / "eval" / f"{name}.jsonl")
        for name in ("items", "traces")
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
                        messages=prompt["messages"](item, trace["call"]),
                        temperature=0.0,
                        max_tokens=args.max_tokens,
                        response_format={"type": "json_object", "schema": prompt["schema"]},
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
                            "niceness": os.nice(0),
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
    have = [json.loads(line)["task_id"] for line in completions.read_text().splitlines()]
    if have != want:
        raise SystemExit(f"{len(have)} of {len(want)} completions on disk; rerun to resume")
    logs = [json.loads(line) for line in sessions.read_text().splitlines()]
    manifest = {
        "arm": args.arm,
        "completions_sha256": sha256_of(completions),
        "decoding": {
            "max_tokens": args.max_tokens,
            "n_ctx": 4096,
            "prefix_cache": "llama.cpp reuses the longest common prompt prefix, in task order",
            "response_schema_sha256": schema_sha(prompt["schema"]),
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
        "model": MODEL_FILE,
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
        "split": "eval",
        "task_list_sha256": task_list_sha256(rows),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["effort"], sort_keys=True))


if __name__ == "__main__":
    main()
