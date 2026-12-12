"""Decode stress tasks under the protocol 1.2 prompt with a local GGUF model on a CPU.

Not part of `make validate`: it needs `llama-cpp-python` and a model file. `make stress12-decode`
installs the pinned runtime into a scratch environment and calls this script.

Resumable. Each completion is appended and flushed as it arrives, and each session appends one
line to `sessions.jsonl` beside it with the CPU-seconds and tokens it spent. A rerun skips the
task ids already on disk and decodes the rest in task order. The manifest is written when the
last task is on disk; its effort block is the sum over sessions. A file whose rows are not a
prefix of the task list is refused, not patched.

Temperature is 0 and the sampler seed is 0. The reply is constrained to `RESPONSE_SCHEMA`
; that is a decoding setting recorded in the
manifest. The script scores nothing.

    python scripts/stress12_decode.py --gguf PATH --repo ORG/NAME --revision SHA \
        --seed 1777 --per-recipe 2 --arm NAME --out /tmp/pilot [--recipes a,b]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import time
from pathlib import Path

from proctor_eval.strict_json import strict_json_lines
from proctor_forge.stress import generate_stress, recipe_of
from proctor_judge.completions import sha256_of, write_row
from proctor_judge.prompt12 import PROMPT_VERSION, RESPONSE_SCHEMA, SYSTEM_12, messages_12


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-recipe", type=int, required=True)
    parser.add_argument("--recipes", default="")
    parser.add_argument("--arm", required=True)
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import llama_cpp

    keep = {name for name in args.recipes.split(",") if name}
    rows = [
        (task, trace)
        for task, trace in generate_stress(args.seed)
        if int(task.task_id.rsplit("-", 1)[1]) < args.per_recipe
        and (not keep or recipe_of(task) in keep)
    ]
    want = [task.task_id for task, _ in rows]
    folder = args.out / f"seed-{args.seed}" / args.arm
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
    schema, system = RESPONSE_SCHEMA, SYSTEM_12
    if todo:
        llm = llama_cpp.Llama(
            model_path=str(args.gguf),
            n_ctx=4096,
            n_threads=args.threads,
            seed=0,
            verbose=False,
        )
        wall = time.monotonic()
        cpu = time.process_time()
        prompt_tokens = 0
        completion_tokens = 0
        count = 0
        try:
            with completions.open("a") as handle:
                for task, trace in todo:
                    reply = llm.create_chat_completion(
                        messages=messages_12(task, trace, system),
                        temperature=0.0,
                        max_tokens=args.max_tokens,
                        response_format={"type": "json_object", "schema": schema},
                    )
                    write_row(handle, task.task_id, reply["choices"][0]["message"]["content"] or "")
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
                            "peak_rss_mb": round(
                                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
                            ),
                            "prompt_tokens": prompt_tokens,
                            "tasks": count,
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
        "data_seed": args.seed,
        "decoding": {
            "max_tokens": args.max_tokens,
            "n_ctx": 4096,
            "prefix_cache": "llama.cpp reuses the longest common prompt prefix, in task order",
            "response_schema_sha256": hashlib.sha256(
                json.dumps(schema, sort_keys=True).encode()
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
            "threads": args.threads,
            "usd": 0,
            "wall_seconds": round(sum(item["wall_seconds"] for item in logs), 1),
        },
        "host": {
            "cpu": _cpu_model(),
            "logical_cpus": os.cpu_count(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "model": {
            "file": args.gguf.name,
            "file_sha256": _file_sha256(args.gguf),
            "repo": args.repo,
            "revision": args.revision,
        },
        "n": len(rows),
        "per_recipe": args.per_recipe,
        "prompt": {
            "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
            "version": PROMPT_VERSION,
        },
        "protocol": "1.2",
        "recipes": sorted(keep) if keep else "all",
        "runtime": {"llama_cpp_python": llama_cpp.__version__},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["effort"], sort_keys=True))


if __name__ == "__main__":
    main()
