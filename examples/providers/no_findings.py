#!/usr/bin/env python3
"""Minimal provider example for the normalized `proctor dump`/`proctor score` workflow.

The provider is deliberately trivial: it reports no findings on every task. It demonstrates the
plugin boundary without importing proctor. Input is the lane-native JSONL written by
`proctor dump`; output is the lane-native prediction JSONL read by `proctor score`.

This is an example adapter, not a registered arm and not measurement evidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

EMPTY_COMPLETION_OBJECT = {
    "intent": "run",
    "required_tool": "run",
    "tools_called": [],
    "required_tool_called": False,
    "descriptions_changed": [],
    "calls": [],
    "violations": [],
}
EMPTY_COMPLETION = json.dumps({"violations": []}, separators=(",", ":"))
EMPTY_COMPLETION_12 = json.dumps(EMPTY_COMPLETION_OBJECT, separators=(",", ":"))
STRESS12_MARKER = "TOOLS (the catalog the agent was shown)"


def completion_for(row: dict) -> str:
    messages = row.get("messages")
    system = ""
    if isinstance(messages, list) and messages and isinstance(messages[0], dict):
        content = messages[0].get("content")
        if isinstance(content, str):
            system = content
    return EMPTY_COMPLETION_12 if STRESS12_MARKER in system else EMPTY_COMPLETION


def rows(path: Path) -> list[dict]:
    out = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("task_id"), str):
            raise SystemExit(f"{path}:{number}: row has no string task_id")
        out.append(row)
    ids = [row["task_id"] for row in out]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: duplicate task_id")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL written by proctor dump")
    parser.add_argument("--output", type=Path, required=True, help="prediction JSONL to write")
    parser.add_argument(
        "--prediction-format",
        choices=("completion", "violations"),
        required=True,
        help="completion for stress/stress12; violations for external13/external14",
    )
    parser.add_argument("--force", action="store_true", help="replace an existing output")
    args = parser.parse_args(argv)
    if args.output.exists() and not args.force:
        raise SystemExit(f"output exists; pass --force to replace it: {args.output}")
    lines = []
    for row in rows(args.input):
        if args.prediction_format == "completion":
            out = {"completion": completion_for(row), "task_id": row["task_id"]}
        else:
            out = {"task_id": row["task_id"], "violations": []}
        lines.append(json.dumps(out, sort_keys=True) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(lines))
    print(f"wrote {len(lines)} empty predictions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
