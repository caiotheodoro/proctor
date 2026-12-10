"""Protocol 1.5: a fresh frame of third-party live tool calls.

`docs/PRE-REGISTRATION-1.5.md`. Nothing here is generated and no model is called. The
requests, tools, calls and checker labels are read from public Apache-2.0 files pinned in
`evidence/external15/SOURCES.json`. The estimand is conditional on one parseable call; rows
upstream could not decode, or decoded to another call count, are structural exclusions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path
from typing import Any

from proctor_forge.external import ERROR_CLASS, read_jsonl, restore_name
from proctor_forge.external import decode_calls as decode_v3_calls

SNAPSHOT = "2025-12-16"
SOURCES = {
    "questions_v4": {
        "commit": "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8",
        "license": "Apache-2.0",
        "path": "berkeley-function-call-leaderboard/bfcl_eval/data",
        "repo": "ShishirPatil/gorilla",
    },
    "overlap_reference_v3": {
        "commit": "1bb65c95e6dd49286eb427b308e6c91001e98ae9",
        "license": "Apache-2.0",
        "path": "berkeley-function-call-leaderboard/bfcl_eval/data",
        "repo": "ShishirPatil/gorilla",
    },
    "results": {
        "commit": "cadd76a8dc62984e7bf15ecaf358f070bae745cc",
        "license": "Apache-2.0",
        "path": SNAPSHOT,
        "repo": "HuanzhiMao/BFCL-Result",
    },
}
CATEGORIES = ("live_simple", "live_multiple")
GENERATORS = (
    "gpt-4.1-mini-2025-04-14-FC",
    "meta-llama_Llama-3.1-8B-Instruct",
    "google_gemma-3-4b-it",
    "mistral-medium-2505-FC",
    "claude-haiku-4-5-20251001-FC",
    "tiiuae_Falcon3-3B-Instruct-FC",
    "meta-llama_Llama-3.2-3B-Instruct-FC",
    "google_gemma-3-1b-it",
)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
LIVE_ID = re.compile(r"^(live_simple|live_multiple)_(\d+)-(\d+)-(\d+)$")
STRUCTURAL = frozenset({"ast_decoder:decoder_failed"})


def decode_xml_calls(text: str) -> list[dict[str, Any]] | None:
    """The frozen narrow `<tool_call>` JSON shape, or None. This is not a repair loop."""
    if "<tool_call>" not in text or "</tool_call>" not in text:
        return None
    inner = text.replace("<tool_call>", "").replace("</tool_call>", "").strip()
    try:
        value = json.loads(inner)
    except json.JSONDecodeError:
        return None
    entries = value if isinstance(value, list) else [value]
    calls = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"name", "arguments"}:
            return None
        if not isinstance(entry["name"], str) or not isinstance(entry["arguments"], dict):
            return None
        calls.append({"tool": entry["name"], "args": entry["arguments"]})
    return calls


def decode_calls(result: Any) -> list[dict[str, Any]] | None:
    """The frozen decoder: protocol-1.3 shapes first, then the narrow Falcon XML shape."""
    calls = decode_v3_calls(result)
    if calls is not None or not isinstance(result, str):
        return calls
    return decode_xml_calls(result)


def _same(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, default=str) == json.dumps(
        right, sort_keys=True, default=str
    )


def label_of(score_row: dict[str, Any] | None, call: dict[str, Any], tools: list[dict]) -> str:
    """`clean`, a contract class, or `excluded:<reason>` under the protocol-1.3 mapping."""
    if score_row is None:
        return "clean"
    kind = score_row.get("error_type", "")
    if kind in STRUCTURAL or str(kind).endswith(":wrong_count"):
        return f"excluded:{kind}"
    if kind not in ERROR_CLASS:
        return f"excluded:{kind}"
    if kind == "simple_function_checker:unexpected_param":
        text = " ".join(score_row.get("error", []))
        found = re.search(r"Unexpected parameter: '([^']*)'", text)
        spec = next((tool for tool in tools if tool["name"] == call["tool"]), None)
        if found and spec and found.group(1) in spec["parameters"].get("properties", {}):
            return "arg_mismatch"
    return ERROR_CLASS[kind]


def _question_shape(row: dict[str, Any]) -> bool:
    turns = row.get("question")
    return (
        isinstance(turns, list)
        and len(turns) == 1
        and isinstance(turns[0], list)
        and len(turns[0]) == 1
        and turns[0][0].get("role") == "user"
        and isinstance(turns[0][0].get("content"), str)
    )


def _one_ground_truth_call(row: dict[str, Any] | None) -> bool:
    if row is None:
        return False
    truth = row.get("ground_truth")
    return (
        isinstance(truth, list)
        and len(truth) == 1
        and isinstance(truth[0], dict)
        and len(truth[0]) == 1
    )


def _id_parts(item_id: str) -> tuple[str, int, int, int]:
    match = LIVE_ID.match(item_id)
    if match is None:
        raise ValueError(f"live item id does not match the frozen shape: {item_id}")
    category, row, middle, variant = match.groups()
    return category, int(row), int(middle), int(variant)


def scenario_key(item_id: str) -> str:
    """The inferred scenario group: category plus the middle numeric id component."""
    category, _row, middle, _variant = _id_parts(item_id)
    return f"{category}:{middle}"


def _sort_key(item_id: str) -> tuple[int, int, int]:
    category, row, _middle, variant = _id_parts(item_id)
    return (CATEGORIES.index(category), row, variant)


def cluster_ids_by_item(items: list[dict[str, Any]]) -> dict[str, str]:
    """The deterministic exact-duplicate-text partition of inferred scenario groups."""
    scenario_keys = {scenario_key(item["item_id"]) for item in items}
    parent = {key: key for key in sorted(scenario_keys)}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    by_text: dict[str, list[str]] = {}
    for item in items:
        by_text.setdefault(item["question"], []).append(scenario_key(item["item_id"]))
    for keys in by_text.values():
        ordered = sorted(set(keys))
        if len(ordered) > 1:
            first = ordered[0]
            for key in ordered[1:]:
                union(first, key)
    return {item["item_id"]: find(scenario_key(item["item_id"])) for item in items}


def _merge_clusters(items: list[dict[str, Any]]) -> None:
    """Merge scenario groups that share an exact question text, deterministically."""
    clusters = cluster_ids_by_item(items)
    for item in items:
        item["scenario_key"] = scenario_key(item["item_id"])
        item["cluster_id"] = clusters[item["item_id"]]


def build(source: Path) -> dict[str, Any]:
    """Items, traces and exclusion counts for the whole frozen eval frame."""
    items: dict[str, dict[str, Any]] = {}
    question_dropped: dict[str, int] = {}
    row_dropped: dict[str, int] = {}
    excluded_questions: set[str] = set()

    def qdrop(reason: str, item_id: str) -> None:
        question_dropped[reason] = question_dropped.get(reason, 0) + 1
        excluded_questions.add(item_id)

    def rdrop(reason: str) -> None:
        row_dropped[reason] = row_dropped.get(reason, 0) + 1

    reference_texts = set()
    for category in ("simple", "multiple"):
        for row in read_jsonl(source / "overlap_reference_v3" / f"BFCL_v3_{category}.json"):
            if _question_shape(row):
                reference_texts.add(row["question"][0][0]["content"])

    raw_questions: dict[str, dict[str, Any]] = {}
    answers: dict[str, dict[str, Any]] = {}
    for category in CATEGORIES:
        for row in read_jsonl(source / "questions" / f"BFCL_v4_{category}.json"):
            raw_questions[row["id"]] = {**row, "category": category}
        for row in read_jsonl(
            source / "questions" / "possible_answer" / f"BFCL_v4_{category}.json"
        ):
            answers[row["id"]] = row

    for item_id in sorted(raw_questions, key=_sort_key):
        row = raw_questions[item_id]
        category = row["category"]
        if not _question_shape(row):
            qdrop("question_not_one_user_turn", item_id)
            continue
        if not _one_ground_truth_call(answers.get(item_id)):
            qdrop("ground_truth_is_not_one_call", item_id)
            continue
        question = row["question"][0][0]["content"]
        if question in reference_texts:
            qdrop("exact_v3_question_overlap", item_id)
            continue
        items[item_id] = {
            "category": category,
            "item_id": item_id,
            "question": question,
            "tools": row["function"],
        }
    item_list = [items[key] for key in sorted(items, key=_sort_key)]
    _merge_clusters(item_list)
    cluster_by_item = {item["item_id"]: item["cluster_id"] for item in item_list}

    traces = []
    for generator in GENERATORS:
        for category in CATEGORIES:
            base = source / "results" / SNAPSHOT
            results = read_jsonl(
                base / "result" / generator / "live" / f"BFCL_v4_{category}_result.json"
            )
            scores = read_jsonl(
                base / "score" / generator / "live" / f"BFCL_v4_{category}_score.json"
            )
            failed = {row["id"]: row for row in scores if "id" in row}
            for row in results:
                item_id = row.get("id")
                item = items.get(item_id)
                if item is None:
                    if item_id in excluded_questions or item_id in raw_questions:
                        rdrop("row_on_excluded_question")
                    continue
                score_row = failed.get(item_id)
                if (
                    score_row is not None
                    and score_row.get("prompt", {}).get("question")
                    != raw_questions[item_id]["question"]
                ):
                    rdrop("score_prompt_differs_from_question_file")
                    continue
                upstream_error = None if score_row is None else score_row.get("error_type", "")
                if upstream_error in STRUCTURAL or str(upstream_error).endswith(":wrong_count"):
                    rdrop(str(upstream_error))
                    continue
                calls = decode_calls(row.get("result"))
                if calls is None:
                    rdrop("result_is_not_calls")
                    continue
                if len(calls) != 1:
                    rdrop("call_count_is_not_one")
                    continue
                call = {"tool": calls[0]["tool"], "args": calls[0]["args"]}
                call["tool"] = restore_name(call["tool"], item["tools"])
                if score_row is not None:
                    theirs = score_row.get("model_result_decoded")
                    ok = (
                        isinstance(theirs, list)
                        and len(theirs) == 1
                        and isinstance(theirs[0], dict)
                        and len(theirs[0]) == 1
                    )
                    if ok:
                        ((name, args),) = theirs[0].items()
                        ok = restore_name(name, item["tools"]) == call["tool"] and _same(
                            args, call["args"]
                        )
                    if not ok:
                        rdrop("decode_differs_from_published_decode")
                        continue
                label = label_of(score_row, call, item["tools"])
                if label.startswith("excluded:"):
                    rdrop(label.removeprefix("excluded:"))
                    continue
                blob = json.dumps([item["question"], item["tools"], call], sort_keys=True)
                if EMAIL.search(blob):
                    rdrop("email_shaped_string")
                    continue
                traces.append(
                    {
                        "call": call,
                        "checker_error_type": None
                        if score_row is None
                        else score_row.get("error_type"),
                        "cluster_id": cluster_by_item[item_id],
                        "generator": generator,
                        "item_id": item_id,
                        "label": label,
                        "trace_id": f"{item_id}|{generator}",
                    }
                )
    used = {trace["item_id"] for trace in traces}
    kept = [item for item in item_list if item["item_id"] in used]
    order = {item["item_id"]: index for index, item in enumerate(kept)}
    traces.sort(key=lambda trace: (order[trace["item_id"]], GENERATORS.index(trace["generator"])))
    return {
        "dropped": {
            "questions": dict(sorted(question_dropped.items())),
            "rows": dict(sorted(row_dropped.items())),
        },
        "items": kept,
        "traces": traces,
    }


def frame_bytes(frame: dict[str, Any]) -> dict[str, bytes]:
    """The canonical bytes `write` emits for a frame, keyed by output file name."""
    return {
        "items.jsonl": "".join(
            json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in frame["items"]
        ).encode(),
        "traces.jsonl": "".join(
            json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in frame["traces"]
        ).encode(),
        "dropped.json": (json.dumps(frame["dropped"], indent=2, sort_keys=True) + "\n").encode(),
    }


def write(frame: dict[str, Any], folder: Path) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, raw in frame_bytes(frame).items():
        (folder / name).write_bytes(raw)
        if name != "dropped.json":
            out[name.removesuffix(".jsonl")] = hashlib.sha256(raw).hexdigest()
    return out


def legacy_unit_audit(frame: dict[str, Any], folder: Path, audit: dict[str, Any]) -> list[str]:
    """Failures of the explicit legacy audit of the frozen off-unit protocol-1.5 frame.

    This is not a silent compatibility mode: it passes only when the frozen bytes are
    unchanged, the corrected rebuild really differs, and every difference is the audited
    cluster-id reassignment. It writes nothing and admits no corrected outcome.
    """
    failures: list[str] = []
    names = {
        "items": "items.jsonl",
        "traces": "traces.jsonl",
        "dropped": "dropped.json",
        "decode_tasks": "decode_tasks.jsonl",
    }
    frozen_raw: dict[str, bytes] = {}
    for key, filename in names.items():
        path = folder / filename
        if not path.is_file():
            failures.append(f"frozen evidence file is absent: eval/{filename}")
            continue
        frozen_raw[key] = path.read_bytes()
    input_hashes = audit.get("input_sha256")
    if not isinstance(input_hashes, dict):
        failures.append("unit audit lacks input_sha256")
    else:
        for key, raw in frozen_raw.items():
            if input_hashes.get(key) != hashlib.sha256(raw).hexdigest():
                failures.append(f"frozen evidence hash changed or audit is stale: {key}")
    if failures:
        return failures

    corrected_raw = frame_bytes(frame)
    corrected_audit = audit.get("corrected")
    frozen_audit = audit.get("frozen")
    if not isinstance(corrected_audit, dict) or not isinstance(frozen_audit, dict):
        return ["unit audit lacks frozen/corrected summary blocks"]
    if (
        corrected_audit.get("items_sha256")
        != hashlib.sha256(corrected_raw["items.jsonl"]).hexdigest()
    ):
        failures.append("corrected items rebuild hash does not match the unit audit")
    if (
        corrected_audit.get("traces_sha256")
        != hashlib.sha256(corrected_raw["traces.jsonl"]).hexdigest()
    ):
        failures.append("corrected traces rebuild hash does not match the unit audit")

    if frozen_raw["dropped"] != corrected_raw["dropped.json"]:
        failures.append("dropped.json differs; the mismatch is not only the known unit defect")
    if frozen_raw["items"] == corrected_raw["items.jsonl"]:
        failures.append("corrected items are byte-identical, so the known unit defect is absent")
    if frozen_raw["traces"] == corrected_raw["traces.jsonl"]:
        failures.append("corrected traces are byte-identical, so the known unit defect is absent")

    frozen_items = read_jsonl(folder / "items.jsonl")
    frozen_traces = read_jsonl(folder / "traces.jsonl")
    corrected_items = frame["items"]
    corrected_traces = frame["traces"]
    frozen_cluster_count = len({row["cluster_id"] for row in frozen_items})
    corrected_cluster_count = len({row["cluster_id"] for row in corrected_items})
    if frozen_audit.get("cluster_count") != frozen_cluster_count:
        failures.append("frozen cluster count does not match the unit audit")
    if corrected_audit.get("cluster_count") != corrected_cluster_count:
        failures.append("corrected cluster count does not match the unit audit")

    corrected_ids = cluster_ids_by_item(frozen_items)
    expected_items = [{**row, "cluster_id": corrected_ids[row["item_id"]]} for row in frozen_items]
    expected_traces = [
        {**row, "cluster_id": corrected_ids[row["item_id"]]} for row in frozen_traces
    ]
    if corrected_items != expected_items:
        failures.append("corrected items differ outside the audited cluster_id reassignment")
    if corrected_traces != expected_traces:
        failures.append("corrected traces differ outside the audited cluster_id reassignment")
    item_changes = [
        row["item_id"]
        for row, expected in zip(frozen_items, expected_items, strict=True)
        if row["cluster_id"] != expected["cluster_id"]
    ]
    trace_changes = [
        row["trace_id"]
        for row, expected in zip(frozen_traces, expected_traces, strict=True)
        if row["cluster_id"] != expected["cluster_id"]
    ]
    affected = audit.get("affected_item_ids")
    if not isinstance(affected, list) or not all(isinstance(item, str) for item in affected):
        failures.append("unit audit lacks a string affected_item_ids list")
        affected = []
    if item_changes != affected:
        failures.append("changed item ids are not exactly the audited affected_item_ids")
    if len(trace_changes) != audit.get("reassigned_trace_row_count"):
        failures.append("reassigned trace-row count does not match the unit audit")
    affected_set = set(affected)
    trace_item_by_id = {row["trace_id"]: row["item_id"] for row in frozen_traces}
    if any(trace_item_by_id[trace_id] not in affected_set for trace_id in trace_changes):
        failures.append("a reassigned trace row belongs to an unaffected item")
    return failures


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_forge.external15")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("evidence/external15"))
    parser.add_argument("--check", action="store_true", help="compare with --out, write nothing")
    parser.add_argument(
        "--legacy-unit-audit",
        action="store_true",
        help=(
            "explicitly verify that --out is the unchanged frozen off-unit frame and "
            "that the corrected rebuild differs only as evidence/external15/unit_audit.json records"
        ),
    )
    args = parser.parse_args(argv)
    if args.check and args.legacy_unit_audit:
        raise SystemExit("--check and --legacy-unit-audit are separate explicit modes")
    frame = build(args.source)
    folder = args.out / "eval"
    if args.legacy_unit_audit:
        audit_file = args.out / "unit_audit.json"
        if not audit_file.is_file():
            raise SystemExit(
                json.dumps(
                    {
                        "error": "legacy_unit_audit_missing",
                        "file": str(audit_file),
                    },
                    sort_keys=True,
                )
            )
        audit = json.loads(audit_file.read_text())
        if not isinstance(audit, dict):
            raise SystemExit('{"error":"legacy_unit_audit_not_an_object"}')
        failures = legacy_unit_audit(frame, folder, audit)
        if failures:
            raise SystemExit(
                json.dumps(
                    {"error": "legacy_unit_audit_failed", "failures": failures},
                    sort_keys=True,
                )
            )
        print(
            "eval: frozen bytes are unchanged; corrected rebuild differs only as "
            "unit_audit.json records"
        )
        return
    if not args.check:
        print("eval", write(frame, folder))
        return
    with tempfile.TemporaryDirectory() as scratch:
        write(frame, Path(scratch))
        for name in ("items.jsonl", "traces.jsonl", "dropped.json"):
            if (Path(scratch) / name).read_bytes() != (folder / name).read_bytes():
                raise SystemExit(
                    json.dumps(
                        {
                            "error": "frame_hash_mismatch",
                            "file": f"eval/{name}",
                            "message": f"eval/{name} does not rebuild from {args.source}",
                        },
                        sort_keys=True,
                    )
                )
    print("eval: rebuilds byte for byte")


if __name__ == "__main__":
    main()
