"""Decode one protocol 1.5 prompt arm with the pinned local GGUF model on a CPU.

Not part of `make validate`: it needs `llama-cpp-python` and the pinned 14B model file. The
run reads only the labelless frozen `decode_tasks.jsonl` for task content. Checker labels stay
in the separate scoring frame, which this script does not open. Output must be outside the
repository so inference can start and end with a clean git tree; copying a finished artifact
into `evidence/` is a post-inference publication step.

The checkpoint rule is fail-closed: rows not covered by a closed session record are never
deleted, rewritten, estimated, or silently resumed. They make the checkpoint structurally
unadmissible. A graceful interruption closes its session in the `finally` block and can be
resumed exactly; SIGKILL or power loss after a row flush but before session close leaves a
permanent structured failure rather than manufactured provenance.

    python scripts/nice10_run.py scripts/external15_decode.py --gguf PATH \
        --arm ext15_qwen14b_q4_p13 --out /tmp/proctor15-evidence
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
import sys
import time
from pathlib import Path
from typing import Any

from proctor_eval.external14 import reconcile_sessions, reconciliation_is_explicit
from proctor_eval.external15 import (
    DECODE_TASKS_SHA256,
    HOSTED_EVIDENCE_ROLE,
    HOSTED_REPRODUCTION_THREADS,
    MODEL_ARMS,
    MODEL_FILE,
    PROMPTS,
    REGISTERED_DECODING,
    REGISTERED_EVIDENCE_ROLE,
    REGISTERED_FRAME_HASHES,
    REGISTERED_RUNTIME,
    REGISTERED_SOURCE_MANIFEST_SHA256,
    _session_provenance_bound,
    decode_task_id_sha256,
    load_decode_tasks,
    schema_sha,
    system_sha,
)
from proctor_eval.score import ROOT
from proctor_judge.completions import write_row


def fail(code: str, message: str, **extra: object) -> None:
    print(json.dumps({"error": code, "message": message, **extra}, sort_keys=True), file=sys.stderr)
    raise SystemExit(2)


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
    try:
        digest = _file_sha256(path)
    except OSError as exc:
        fail("gguf_unreadable", str(exc), path=str(path))
    if digest != MODEL_FILE["file_sha256"]:
        fail(
            "gguf_sha256_mismatch",
            "GGUF SHA-256 mismatch; refusing before inference",
            observed=digest,
            registered=MODEL_FILE["file_sha256"],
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


def _parse_utc_z_seconds(value: str) -> datetime.datetime | None:
    try:
        return datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.UTC)
    except ValueError:
        return None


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


def _inside_repository(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return False
    return True


def _decoding(threads: int) -> dict[str, Any]:
    return {**REGISTERED_DECODING, "threads": threads}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def checkpoint_failure(
    done: list[str], logs: list[dict[str, Any]], arm: str
) -> dict[str, Any] | None:
    """The fail-closed crash rule for rows outside every closed session."""
    reconciliation = reconcile_sessions(done, logs, arm, allow_legacy=False)
    if reconciliation["unlogged_rows"] or not reconciliation_is_explicit(reconciliation):
        return {
            "error": "unlogged_rows_fail_closed",
            "message": (
                "completion rows outside closed sessions make this checkpoint permanently "
                "unadmissible; do not delete, rewrite, estimate, or resume over them"
            ),
            "reconciliation": reconciliation,
        }
    return None


def predecessor_reasons(folder: Path, want: list[str]) -> tuple[list[str], dict[str, Any] | None]:
    """Label-free harness gate for p13 completion before p14 inference starts.

    This is not the scoring loader. The card independently performs the strict binding against
    the separate label-bearing scoring frame before admitting either arm.
    """
    reasons: list[str] = []
    manifest_path = folder / "manifest.json"
    completions_path = folder / "completions.jsonl"
    sessions_path = folder / "sessions.jsonl"
    if not all(path.is_file() for path in (manifest_path, completions_path, sessions_path)):
        return ["p13 manifest, completions and sessions are not all present"], None
    try:
        manifest = json.loads(manifest_path.read_text())
        raw = completions_path.read_bytes()
        rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
        logs = _read_jsonl(sessions_path)
    except (ValueError, UnicodeDecodeError) as exc:
        return [f"p13 artifact is not parseable: {exc}"], None
    ids = [row.get("task_id") if isinstance(row, dict) else None for row in rows]
    reconciliation = reconcile_sessions(ids, logs, "ext15_qwen14b_q4_p13", allow_legacy=False)
    checks = {
        "arm": manifest.get("arm") == "ext15_qwen14b_q4_p13",
        "completion_count": len(ids) == len(want),
        "completion_hash": manifest.get("completions_sha256") == hashlib.sha256(raw).hexdigest(),
        "decode_task_list": manifest.get("decode_task_list_sha256") == DECODE_TASKS_SHA256,
        "evidence_role": manifest.get("evidence_role") == REGISTERED_EVIDENCE_ROLE,
        "frame_sha256": manifest.get("frame_sha256") == REGISTERED_FRAME_HASHES,
        "model_file": manifest.get("model_file_sha256") == MODEL_FILE["file_sha256"],
        "reconciliation": reconciliation_is_explicit(reconciliation)
        and reconciliation["unlogged_rows"] == 0,
        "runtime": manifest.get("runtime") == REGISTERED_RUNTIME,
        "session_provenance": bool(logs)
        and _session_provenance_bound(
            logs, REGISTERED_DECODING["threads"], ids, REGISTERED_FRAME_HASHES
        ),
        "task_ids": ids == want,
        "threads": all(item.get("threads") == REGISTERED_DECODING["threads"] for item in logs),
    }
    reasons.extend(f"p13 predecessor binding failed: {key}" for key, ok in checks.items() if not ok)
    return reasons, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=tuple(MODEL_ARMS))
    parser.add_argument(
        "--tasks",
        type=Path,
        default=ROOT / "evidence" / "external15" / "eval" / "decode_tasks.jsonl",
        help="the labelless frozen decode task list; the only task-content input",
    )
    parser.add_argument("--max-tokens", type=int, default=REGISTERED_DECODING["max_tokens"])
    parser.add_argument("--threads", type=int, default=REGISTERED_DECODING["threads"])
    parser.add_argument(
        "--descriptive-hosted",
        action="store_true",
        help="label the artifact as a descriptive hosted reproduction, never registered evidence",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="scratch output root outside the repository; finished evidence is copied later",
    )
    args = parser.parse_args()

    if args.max_tokens != REGISTERED_DECODING["max_tokens"]:
        fail("frozen_decode_parameter", "max_tokens is frozen at 200")
    if args.descriptive_hosted:
        if args.threads != HOSTED_REPRODUCTION_THREADS:
            fail(
                "frozen_decode_parameter",
                "the descriptive hosted reproduction is fixed at 4 threads",
            )
        evidence_role = HOSTED_EVIDENCE_ROLE
    else:
        if args.threads != REGISTERED_DECODING["threads"]:
            fail("frozen_decode_parameter", "the registered VM decode is frozen at 3 threads")
        evidence_role = REGISTERED_EVIDENCE_ROLE
    if _inside_repository(args.out):
        fail(
            "output_inside_repository",
            "decode output must be outside the repository so inference can run from a clean tree",
            out=str(args.out),
        )
    runtime_version = _llama_cpp_version()
    if runtime_version != REGISTERED_RUNTIME["llama_cpp_python"]:
        fail(
            "runtime_version_mismatch",
            "llama-cpp-python is frozen before import and use",
            observed=runtime_version,
            registered=REGISTERED_RUNTIME["llama_cpp_python"],
        )

    try:
        tasks = load_decode_tasks(args.tasks)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        fail("decode_tasks_unavailable", str(exc), path=str(args.tasks))
    try:
        tasks_sha = _file_sha256(args.tasks)
    except OSError as exc:
        fail("decode_tasks_unavailable", str(exc), path=str(args.tasks))
    if tasks_sha != DECODE_TASKS_SHA256:
        fail(
            "decode_tasks_sha256_mismatch",
            "the labelless decode task list is not the frozen registered file",
            observed=tasks_sha,
            registered=DECODE_TASKS_SHA256,
        )
    want = [row["task_id"] for row in tasks]
    if not want:
        fail("empty_task_list", "the frozen decode task list is empty")
    model_file_sha256 = require_registered_gguf(args.gguf)
    if os.nice(0) != REGISTERED_RUNTIME["niceness"]:
        fail(
            "niceness_mismatch",
            "the decode must run at exact niceness 10 before model import or use",
            observed=os.nice(0),
            registered=REGISTERED_RUNTIME["niceness"],
        )

    prompt_id = MODEL_ARMS[args.arm]
    prompt = PROMPTS[prompt_id]
    folder = args.out / "eval" / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    completions = folder / "completions.jsonl"
    sessions = folder / "sessions.jsonl"
    done: list[str] = []
    if completions.is_file():
        try:
            done = [json.loads(line)["task_id"] for line in completions.read_text().splitlines()]
        except (ValueError, KeyError) as exc:
            fail("checkpoint_malformed", str(exc), path=str(completions))
    if done != want[: len(done)]:
        fail("checkpoint_not_exact_prefix", f"{completions} is not a prefix of the task list")
    logs: list[dict[str, Any]] = []
    if sessions.is_file():
        try:
            logs = _read_jsonl(sessions)
        except (ValueError, UnicodeDecodeError) as exc:
            fail("session_log_malformed", str(exc), path=str(sessions))
    crash_failure = checkpoint_failure(done, logs, args.arm)
    if crash_failure is not None:
        print(json.dumps(crash_failure, sort_keys=True), file=sys.stderr)
        raise SystemExit(2)
    if (folder / "manifest.json").is_file():
        fail(
            "arm_already_complete",
            "a complete manifest already exists; exactly one registered decode is allowed",
            arm=args.arm,
        )
    if args.arm == "ext15_qwen14b_q4_p14":
        predecessor_folder = args.out / "eval" / "ext15_qwen14b_q4_p13"
        reasons, predecessor = predecessor_reasons(predecessor_folder, want)
        if predecessor is not None and not reasons:
            predecessor_logs = _read_jsonl(predecessor_folder / "sessions.jsonl")
            try:
                p13_end = max(str(item["ended_utc"]) for item in predecessor_logs)
            except (KeyError, TypeError, ValueError):
                p13_end = ""
            parsed_p13_end = _parse_utc_z_seconds(p13_end)
            if not p13_end:
                reasons.append("p13 predecessor binding failed: completion timestamp")
            elif parsed_p13_end is None:
                reasons.append("p13 predecessor binding failed: malformed completion timestamp")
            else:
                now = datetime.datetime.now(datetime.UTC)
                if now <= parsed_p13_end:
                    reasons.append(
                        "p14 would not start strictly after the recorded p13 completion "
                        "at one-second resolution"
                    )
        if reasons:
            fail(
                "prompt_order_violation",
                "p13 must be complete and strictly label-free artifact-bound "
                "before p14 decode starts",
                reasons=reasons,
            )
    todo = tasks[len(done) :]
    if todo:
        import llama_cpp

        started = _utc()
        start_head, start_dirty = _git_state()
        if start_dirty or start_head == "unavailable":
            fail(
                "git_tree_not_clean",
                "registered decode requires a clean git tree before inference; "
                "write output outside the repository",
                git_head=start_head,
            )
        session_start = len(done)
        llm = llama_cpp.Llama(
            model_path=str(args.gguf),
            n_ctx=REGISTERED_DECODING["n_ctx"],
            n_gpu_layers=REGISTERED_DECODING["n_gpu_layers"],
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
                for task in todo:
                    item = {"question": task["question"], "tools": task["tools"]}
                    reply = llm.create_chat_completion(
                        messages=prompt["messages"](item, task["call"]),
                        temperature=REGISTERED_DECODING["temperature"],
                        max_tokens=args.max_tokens,
                        response_format={"type": "json_object", "schema": prompt["schema"]},
                    )
                    text = reply["choices"][0]["message"]["content"] or ""
                    write_row(handle, task["task_id"], text)
                    os.fsync(handle.fileno())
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
                            "decoding": _decoding(args.threads),
                            "end_task_index_exclusive": end_index,
                            "ended_utc": _utc(),
                            "first_task_id": want[session_start] if count else None,
                            "frame_sha256": REGISTERED_FRAME_HASHES,
                            "git_head_end": end_head,
                            "git_head_start": start_head,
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
                            "runtime": REGISTERED_RUNTIME,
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
                handle.flush()
                os.fsync(handle.fileno())
    raw = completions.read_bytes()
    have = [json.loads(line)["task_id"] for line in raw.decode().splitlines()]
    if have != want:
        fail(
            "incomplete_checkpoint",
            f"{len(have)} of {len(want)} completions on disk; rerun to resume",
        )
    logs = _read_jsonl(sessions)
    reconciliation = reconcile_sessions(have, logs, args.arm, allow_legacy=False)
    if (
        not logs
        or not reconciliation_is_explicit(reconciliation)
        or reconciliation["unlogged_rows"]
    ):
        fail(
            "session_reconciliation_failed",
            "completion rows cannot be reconciled exactly with closed sessions",
            reconciliation=reconciliation,
        )
    if any(item.get("threads") != args.threads for item in logs):
        fail(
            "session_thread_mismatch",
            "session thread counts differ from this arm's evidence role",
        )
    manifest = {
        "arm": args.arm,
        "completions_sha256": hashlib.sha256(raw).hexdigest(),
        "decode_task_list_sha256": DECODE_TASKS_SHA256,
        "decoding": {
            **_decoding(args.threads),
            "prefix_cache": "llama.cpp reuses the longest common prompt prefix, in task order",
            "response_schema_sha256": schema_sha(prompt["schema"]),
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
        "frame_sha256": REGISTERED_FRAME_HASHES,
        "model": MODEL_FILE,
        "model_file_sha256": model_file_sha256,
        "n": len(tasks),
        "prompt": {
            "id": prompt_id,
            "system_sha256": system_sha(prompt["system"]),
            "version": prompt["version"],
        },
        "protocol": "1.5",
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
        "runtime": REGISTERED_RUNTIME,
        "sessions": logs,
        "source_manifest_sha256": REGISTERED_SOURCE_MANIFEST_SHA256,
        "split": "eval",
        "task_list_sha256": decode_task_id_sha256(tasks),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["effort"], sort_keys=True))


if __name__ == "__main__":
    main()
