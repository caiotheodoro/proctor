"""Decode the protocol 1.1 stress population with a local GGUF model on a CPU.

Not part of `make validate`: it needs `llama-cpp-python` and a model file, neither of which is
a dependency of this repository. It writes one raw completion per task, flushed as it arrives,
and a manifest that names the model file by SHA-256. It scores nothing; `proctor_eval.stress`
rescores the completions file with no model library.

The system text is `JUDGE_SYSTEM`, byte for byte, and the user message is `user_message`, as
in the 1.0 judge. Temperature is 0. `--json-object` asks the runtime for grammar-constrained
JSON; that is a decoding setting recorded in the manifest, not a repair of the text.

    python scripts/stress_judge_local.py --gguf PATH --repo ORG/NAME --revision SHA \
        --seed 2999 --limit 4 --arm judge_q4_json --json-object --out evidence/stress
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

from proctor_forge.stress import STRESS_PER_RECIPE, generate_stress
from proctor_judge.completions import sha256_of, write_row
from proctor_judge.judge import messages_for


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
    parser.add_argument("--limit", type=int, default=STRESS_PER_RECIPE)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--json-object", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import llama_cpp

    rows = [
        (task, trace)
        for task, trace in generate_stress(args.seed)
        if int(task.task_id.rsplit("-", 1)[1]) < args.limit
    ]
    folder = args.out / f"seed-{args.seed}" / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    completions = folder / "completions.jsonl"
    llm = llama_cpp.Llama(
        model_path=str(args.gguf),
        n_ctx=4096,
        n_threads=args.threads,
        seed=0,
        verbose=False,
    )
    extra = {"response_format": {"type": "json_object"}} if args.json_object else {}
    wall = time.monotonic()
    cpu = time.process_time()
    prompt_tokens = 0
    completion_tokens = 0
    with completions.open("w") as handle:
        for task, trace in rows:
            reply = llm.create_chat_completion(
                messages=messages_for(task, trace),
                temperature=0.0,
                max_tokens=args.max_tokens,
                **extra,
            )
            write_row(handle, task.task_id, reply["choices"][0]["message"]["content"] or "")
            prompt_tokens += reply["usage"]["prompt_tokens"]
            completion_tokens += reply["usage"]["completion_tokens"]
    manifest = {
        "arm": args.arm,
        "completions_sha256": sha256_of(completions),
        "data_seed": args.seed,
        "decoding": {
            "json_object": args.json_object,
            "max_tokens": args.max_tokens,
            "n_ctx": 4096,
            "sampler_seed": 0,
            "temperature": 0.0,
        },
        "effort": {
            "completion_tokens": completion_tokens,
            "cpu_seconds": round(time.process_time() - cpu, 1),
            "gpu": None,
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "prompt_tokens": prompt_tokens,
            "threads": args.threads,
            "usd": 0,
            "wall_seconds": round(time.monotonic() - wall, 1),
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
        "per_recipe": args.limit,
        "protocol": "1.1",
        "runtime": {"llama_cpp_python": llama_cpp.__version__},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["effort"], sort_keys=True))


if __name__ == "__main__":
    main()
