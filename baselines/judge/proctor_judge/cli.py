"""Run the judge on a split. A missing server is a missing arm, not a score of zero."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from proctor_eval.score import bootstrap_mean
from proctor_forge import generate
from proctor_schema import JUDGE_MODEL

from proctor_judge.completions import score_completions, sha256_of, write_row
from proctor_judge.judge import Transport, live_from_env, messages_for

ROOT = Path(__file__).resolve().parents[3]


def payload_from(scored: dict) -> dict:
    """The judge payload's scored keys, from `score_completions` output."""
    return {
        "losses": {key: bootstrap_mean(values) for key, values in scored["losses"].items()},
        "n": scored["n"],
        "parse_misses": scored["parse_misses"],
        "parsed_nonempty": scored["parsed_nonempty"],
    }


def run(split: str = "test", transport: Transport | None = None, sink: Path | None = None) -> dict:
    """One completion per task, written to `sink` as it arrives, then scored from that text."""
    model, override = JUDGE_MODEL, False
    if transport is None:
        transport, model, override = live_from_env()
    rows = generate(split)
    sink = sink or ROOT / "artifacts" / "judge" / f"{split}.completions.jsonl"
    sink.parent.mkdir(parents=True, exist_ok=True)
    raws: list[str] = []
    with sink.open("w") as handle:
        for task, trace in rows:
            raws.append(transport.complete(messages_for(task, trace)))
            write_row(handle, task.task_id, raws[-1])
    payload = payload_from(score_completions(rows, raws))
    payload.update(
        completions_sha256=sha256_of(sink),
        model=model,
        override=override,
        pinned_model=JUDGE_MODEL,
        split=split,
    )
    return payload


def main(argv: list[str] | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    split = "test"
    if "--split" in args:
        split = args[args.index("--split") + 1]
    try:
        payload = run(split)
    except RuntimeError as exc:
        blocked = ROOT / "artifacts" / "judge" / "BLOCKED.json"
        blocked.parent.mkdir(parents=True, exist_ok=True)
        payload = {"error": "judge_unavailable", "reason": str(exc)}
        blocked.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(json.dumps(payload, sort_keys=True), file=sys.stderr)
        raise SystemExit(2) from exc
    out = ROOT / "artifacts" / "judge" / f"{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(out)


if __name__ == "__main__":
    main()
