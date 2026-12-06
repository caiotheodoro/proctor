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


def _merge_clusters(items: list[dict[str, Any]]) -> None:
    """Merge scenario groups that share an exact question text, deterministically."""
    parent = {scenario_key(item["item_id"]) for item in items}
    parent = {key: key for key in sorted(parent)}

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
        if len(set(keys)) > 1:
            first = sorted(keys)[0]
            for key in keys[1:]:
                union(first, key)
    for item in items:
        item["scenario_key"] = scenario_key(item["item_id"])
        item["cluster_id"] = find(scenario_key(item["item_id"]))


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


def write(frame: dict[str, Any], folder: Path) -> dict[str, str]:
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in ("items", "traces"):
        path = folder / f"{name}.jsonl"
        path.write_text(
            "".join(
                json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n" for row in frame[name]
            )
        )
        out[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "dropped.json").write_text(
        json.dumps(frame["dropped"], indent=2, sort_keys=True) + "\n"
    )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_forge.external15")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("evidence/external15"))
    parser.add_argument("--check", action="store_true", help="compare with --out, write nothing")
    args = parser.parse_args(argv)
    frame = build(args.source)
    folder = args.out / "eval"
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
