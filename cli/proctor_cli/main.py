"""The `proctor` console command.

This is a packaging and reusability surface, not a measurement lane. It exposes the existing
self-reported dump/score interfaces behind one command shape with explicit workspace and output
paths. It never writes a card, never writes under `workspace/evidence`, and never calls a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from proctor_eval import external13, external14, stress, stress12
from proctor_judge.judge import messages_for
from proctor_judge.prompt12 import messages_12

from proctor_cli import CLI_VERSION

SCORE_FORMAT = "proctor.score-result.v1"
LANES_FORMAT = "proctor.lanes.v1"
PROMPT_LANES = ("stress", "stress12")
EXTERNAL_LANES = ("external13", "external14")
LANES = (*PROMPT_LANES, *EXTERNAL_LANES)
PROTOCOLS = {
    "stress": "1.1",
    "stress12": "1.2",
    "external13": "1.3.0",
    "external14": "1.4.0",
}
PROTECTED_CARD_NAMES = {
    "MEASUREMENT_CARD.json",
    "STRESS_CARD.json",
    "STRESS12_CARD.json",
    "STRESS12_SENSITIVITY.json",
    "EXTERNAL13_CARD.json",
    "EXTERNAL14_CARD.json",
    "EXTERNAL15_CARD.json",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _workspace(raw: Path) -> Path:
    path = raw.expanduser().resolve()
    if not path.is_dir():
        raise SystemExit(f"proctor: workspace does not exist or is not a directory: {path}")
    pyproject = path / "pyproject.toml"
    if not pyproject.is_file() or not (path / "evidence").is_dir():
        raise SystemExit(
            "proctor: --workspace must name a proctor repository checkout containing "
            "pyproject.toml and evidence/"
        )
    try:
        project = tomllib.loads(pyproject.read_text()).get("project", {})
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SystemExit(f"proctor: workspace pyproject.toml is unreadable: {exc}") from exc
    if project.get("name") != "proctor":
        raise SystemExit("proctor: --workspace pyproject.toml is not for the proctor project")
    return path


def _output(raw: Path, workspace: Path, force: bool) -> Path:
    path = raw.expanduser().resolve()
    evidence = (workspace / "evidence").resolve()
    if path == evidence or evidence in path.parents:
        raise SystemExit("proctor: refusing to write an output under workspace/evidence")
    if path.parent == workspace and path.name in PROTECTED_CARD_NAMES:
        raise SystemExit(f"proctor: refusing to overwrite measurement card {path.name}")
    if path.exists() and not force:
        raise SystemExit(f"proctor: output exists; pass --force to replace it: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _predictions(raw: Path) -> Path:
    path = raw.expanduser()
    if path.is_symlink() or not path.is_file():
        raise SystemExit(f"proctor: predictions path is not a regular file: {path}")
    return path


def _write(path: Path, text: str) -> None:
    """Write through a same-directory temporary file, then replace the requested output."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text)
    temporary.replace(path)


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


def _check_lane_options(args: argparse.Namespace) -> None:
    lane = args.lane
    split = getattr(args, "split", None)
    sample = bool(getattr(args, "sample", False))
    blind = bool(getattr(args, "blind", False))
    map_out = getattr(args, "map_out", None)
    blind_map = getattr(args, "blind_map", None)
    if lane in PROMPT_LANES:
        if split is not None or sample or blind or map_out is not None or blind_map is not None:
            raise SystemExit(f"proctor: external-frame options do not apply to {lane}")
    elif lane == "external13":
        if args.seed is not None or blind or map_out is not None or blind_map is not None:
            raise SystemExit("proctor: seed/blind options do not apply to external13")
    elif lane == "external14":
        if args.seed is not None or split is not None or sample:
            raise SystemExit("proctor: seed/split/sample options do not apply to external14")


def _stress_dump_rows(lane: str, seed: int | None) -> list[dict[str, Any]]:
    if lane == "stress":
        use_seed = stress.STRESS_EVAL_SEED if seed is None else seed
        return [
            {"messages": messages_for(task, trace), "task_id": task.task_id}
            for task, trace in stress.generate_stress(use_seed)
        ]
    use_seed = stress12.STRESS12_EVAL_SEED if seed is None else seed
    return [
        {"messages": messages_12(task, trace), "task_id": task.task_id}
        for task, trace in stress12.generate_stress(use_seed)
    ]


def _external13_rows(args: argparse.Namespace, workspace: Path) -> list[dict[str, Any]]:
    evidence = workspace / "evidence" / "external13"
    split = "eval" if args.split is None else args.split
    rows = external13.load_frame(split, evidence)
    if args.sample:
        seed = external13.EVAL_SAMPLE_SEED if split == "eval" else external13.DEV_SAMPLE_SEED
        limit = external13.EVAL_ITEMS if split == "eval" else None
        rows = external13.matched_sample(rows, seed, limit)
    return [
        {
            "call": trace["call"],
            "request": item["question"],
            "task_id": trace["trace_id"],
            "tools": item["tools"],
        }
        for item, trace in rows
    ]


def _external14_rows(args: argparse.Namespace, workspace: Path) -> list[dict[str, Any]]:
    if args.map_out is not None and not args.blind:
        raise SystemExit("proctor: dump external14 --map-out is meaningful only with --blind")
    rows = external14.sample(workspace / "evidence" / "external13")
    if args.blind:
        if args.map_out is None:
            raise SystemExit("proctor: dump external14 --blind requires --map-out")
        map_path = args.map_out.expanduser().resolve()
        if map_path == workspace or workspace in map_path.parents:
            raise SystemExit("proctor: the blind scoring map must be outside --workspace")
        if map_path.exists():
            if not args.force:
                raise SystemExit(
                    f"proctor: blind map exists; pass --force to replace it: {map_path}"
                )
            map_path.unlink()
        external14.write_blind_mapping(map_path, rows)
        return [
            {
                "call": trace["call"],
                "request": item["question"],
                "task_id": blind_id,
                "tools": item["tools"],
            }
            for blind_id, (item, trace) in external14.blinded_rows(rows)
        ]
    return [
        {
            "call": trace["call"],
            "generator": trace["generator"],
            "label": trace["label"],
            "request": item["question"],
            "task_id": trace["trace_id"],
            "tools": item["tools"],
        }
        for item, trace in rows
    ]


def dump(args: argparse.Namespace) -> None:
    _check_lane_options(args)
    workspace = _workspace(args.workspace)
    path = _output(args.output, workspace, args.force)
    try:
        if args.lane in PROMPT_LANES:
            rows = _stress_dump_rows(args.lane, args.seed)
        elif args.lane == "external13":
            rows = _external13_rows(args, workspace)
        else:
            rows = _external14_rows(args, workspace)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"proctor: dump failed: {exc}") from exc
    _write(path, _jsonl(rows))
    print(f"proctor: wrote {len(rows)} dump rows to {path}")


def score(args: argparse.Namespace) -> None:
    _check_lane_options(args)
    workspace = _workspace(args.workspace)
    predictions_path = _predictions(args.predictions)
    path = _output(args.output, workspace, args.force)
    try:
        if args.lane == "stress":
            seed = stress.STRESS_EVAL_SEED if args.seed is None else args.seed
            result = stress.score_predictions(predictions_path, seed)
        elif args.lane == "stress12":
            seed = stress12.STRESS12_EVAL_SEED if args.seed is None else args.seed
            result = stress12.score_predictions(predictions_path, seed)
        elif args.lane == "external13":
            result = external13.score_predictions(
                predictions_path, evidence=workspace / "evidence" / "external13"
            )
        else:
            result = external14.score_predictions(
                predictions_path,
                evidence=workspace / "evidence" / "external14",
                evidence13=workspace / "evidence" / "external13",
                blind_map=args.blind_map,
            )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"proctor: scoring failed: {exc}") from exc
    payload = {
        "format": SCORE_FORMAT,
        "lane": args.lane,
        "predictions_sha256": _sha256(predictions_path),
        "protocol": PROTOCOLS[args.lane],
        "result": result,
        "status": "descriptive self-report; not a registered measurement",
    }
    _write(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"proctor: wrote score output to {path}")


def lanes() -> None:
    payload = {
        "format": LANES_FORMAT,
        "lanes": {
            "stress": {
                "dump_row": ["task_id", "messages"],
                "prediction_row": ["task_id", "completion"],
                "protocol": "1.1",
                "subset_scoring": False,
            },
            "stress12": {
                "dump_row": ["task_id", "messages"],
                "prediction_row": ["task_id", "completion"],
                "protocol": "1.2",
                "subset_scoring": True,
            },
            "external13": {
                "dump_row": ["task_id", "request", "tools", "call"],
                "prediction_row": ["task_id", "violations"],
                "protocol": "1.3.0",
                "subset_scoring": True,
            },
            "external14": {
                "dump_row": ["task_id", "request", "tools", "call"],
                "prediction_row": ["task_id", "violations"],
                "protocol": "1.4.0",
                "subset_scoring": True,
            },
        },
        "not_exposed": {
            "external15": (
                "the lane exposes labelless decode tasks but no outside-arm scorer; adding one "
                "here would be a protocol-surface change"
            ),
            "external16": "read-only stage-0 boundary; no adapter or outside-arm scorer exists",
            "protocol-1.0": "the frozen base lane has no outside-arm dump/score entry point",
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="proctor",
        description=(
            "Read-only reusable dump/score interface. Card and evidence commands stay in "
            "the protocol modules; this command never runs inference or writes a measurement card."
        ),
    )
    root.add_argument("--version", action="version", version=f"proctor {CLI_VERSION}")
    sub = root.add_subparsers(dest="command", required=True)
    sub.add_parser("lanes", help="print the supported lane formats as JSON")

    dump_parser = sub.add_parser("dump", help="write lane-native JSONL rows to an explicit output")
    dump_parser.add_argument("lane", choices=LANES)
    dump_parser.add_argument("--workspace", type=Path, required=True)
    dump_parser.add_argument("--output", type=Path, required=True)
    dump_parser.add_argument("--force", action="store_true")
    dump_parser.add_argument("--seed", type=int, help="stress/stress12 generation seed")
    dump_parser.add_argument("--split", choices=("dev", "eval"), help="external13 split")
    dump_parser.add_argument("--sample", action="store_true", help="external13 matched sample")
    dump_parser.add_argument("--blind", action="store_true", help="external14 blind export")
    dump_parser.add_argument("--map-out", type=Path, help="external14 blind scoring map")
    dump_parser.set_defaults(handler=dump)

    score_parser = sub.add_parser("score", help="write a normalized score-output JSON object")
    score_parser.add_argument("lane", choices=LANES)
    score_parser.add_argument("--workspace", type=Path, required=True)
    score_parser.add_argument("--predictions", type=Path, required=True)
    score_parser.add_argument("--output", type=Path, required=True)
    score_parser.add_argument("--force", action="store_true")
    score_parser.add_argument("--seed", type=int, help="stress/stress12 generation seed")
    score_parser.add_argument("--blind-map", type=Path, help="external14 blind scoring map")
    score_parser.set_defaults(handler=score)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "lanes":
        lanes()
        return 0
    args.handler(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
