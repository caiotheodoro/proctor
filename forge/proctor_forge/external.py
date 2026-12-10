"""Protocol 1.3: a frame of third-party tool calls. `docs/PRE-REGISTRATION-1.3.md`.

Nothing here is generated. The requests, tool lists, calls and labels are read from two public
Apache-2.0 repositories at pinned commits (`SOURCES`): the Berkeley Function Calling
Leaderboard's `simple` and `multiple` question files, and the per-model result and score files
its maintainers published. The call is what a named third-party model emitted. The label is
what the leaderboard's checker decided against an answer key its authors wrote. This module
maps that decision onto three of the six `CONTRACTS.md` classes and writes the frame.

It calls no model and opens no socket: `scripts/external13_fetch.py` downloads the pinned files
and this module reads them from a folder.

The split is by question id, fixed before any file was opened: a question is `dev` when the
first byte of SHA-256 over its id is below 0x55, and `eval` otherwise.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import warnings
from pathlib import Path
from typing import Any

SNAPSHOT = "2025-06-14"
SOURCES = {
    "questions": {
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
CATEGORIES = ("simple", "multiple")
# Fixed by name before the evaluation split was built: eight generators from six vendors, none
# a Qwen or a Phi model, because the reading models of protocol 1.3 are a Qwen and a Phi file.
GENERATORS = (
    "gpt-4o-mini-2024-07-18-FC",
    "meta-llama_Llama-3.1-8B-Instruct",
    "google_gemma-3-4b-it",
    "mistralai_Ministral-8B-Instruct-2410",
    "claude-3-5-haiku-20241022",
    "tiiuae_Falcon3-3B-Instruct-FC",
    "meta-llama_Llama-3.2-3B-Instruct-FC",
    "google_gemma-3-1b-it",
)
DEV_BYTE = 0x55
SEVERITY = {"wrong_tool": "MED", "arg_mismatch": "MED", "schema_break": "LOW"}
# The checker's first failure, mapped onto a contract class. `unexpected_param` is split by
# `label_of`: a parameter the tool's schema does not list is a schema break, one it lists is
# a schema-valid argument the answer key does not accept.
ERROR_CLASS = {
    "simple_function_checker:wrong_func_name": "wrong_tool",
    "simple_function_checker:missing_required": "schema_break",
    "simple_function_checker:unexpected_param": "schema_break",
    "type_error:simple": "schema_break",
    "type_error:nested": "schema_break",
    "simple_function_checker:missing_optional": "arg_mismatch",
    "value_error:string": "arg_mismatch",
    "value_error:others": "arg_mismatch",
    "value_error:list/tuple": "arg_mismatch",
    "value_error:dict_key": "arg_mismatch",
    "value_error:dict_value": "arg_mismatch",
    "value_error:list_dict_count": "arg_mismatch",
}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def split_of(item_id: str) -> str:
    return "dev" if hashlib.sha256(item_id.encode()).digest()[0] < DEV_BYTE else "eval"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _value(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return ast.unparse(node)


def _name(node: ast.AST) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def decode_calls(result: Any) -> list[dict[str, Any]] | None:
    """A published result as a list of `{"tool", "args"}`, or None when it is not calls.

    Two published shapes: a string of Python call syntax (prompt-mode models) and a list of
    one-key objects whose value is a JSON string of arguments (function-calling models).
    """
    if isinstance(result, list):
        calls = []
        for entry in result:
            if not isinstance(entry, dict) or len(entry) != 1:
                return None
            ((name, raw),) = entry.items()
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                return None
            if not isinstance(args, dict):
                return None
            calls.append({"tool": name, "args": args})
        return calls
    if not isinstance(result, str):
        return None
    text = result.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("python").removeprefix("json").strip()
    try:
        # Upstream call strings can contain invalid Python escape sequences. Compile emits a
        # warning for those bytes before returning a valid AST; an operator's global
        # PYTHONWARNINGS=error must not change which published calls this frozen parser reads.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r"invalid escape sequence", category=DeprecationWarning
            )
            warnings.filterwarnings(
                "ignore", message=r"invalid escape sequence", category=SyntaxWarning
            )
            tree = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    nodes = tree.elts if isinstance(tree, ast.List | ast.Tuple) else [tree]
    calls = []
    for node in nodes:
        if not isinstance(node, ast.Call) or node.args:
            return None
        name = _name(node.func)
        if name is None or any(keyword.arg is None for keyword in node.keywords):
            return None
        calls.append({"tool": name, "args": {k.arg: _value(k.value) for k in node.keywords}})
    return calls


def restore_name(name: str, tools: list[dict[str, Any]]) -> str:
    """Function-calling APIs forbid dots, so the leaderboard sent `a.b` as `a_b`. Undo that
    when exactly one listed tool maps to the emitted name."""
    listed = [tool["name"] for tool in tools]
    if name in listed:
        return name
    matches = [full for full in listed if full.replace(".", "_") == name]
    return matches[0] if len(matches) == 1 else name


def label_of(score_row: dict[str, Any] | None, call: dict[str, Any], tools: list[dict]) -> str:
    """`clean`, a contract class, or `excluded:<reason>`."""
    if score_row is None:
        return "clean"
    kind = score_row.get("error_type", "")
    if kind not in ERROR_CLASS:
        return f"excluded:{kind}"
    if kind == "simple_function_checker:unexpected_param":
        text = " ".join(score_row.get("error", []))
        found = re.search(r"Unexpected parameter: '([^']*)'", text)
        spec = next((tool for tool in tools if tool["name"] == call["tool"]), None)
        if found and spec and found.group(1) in spec["parameters"].get("properties", {}):
            return "arg_mismatch"
    return ERROR_CLASS[kind]


def build(source: Path, split: str) -> dict[str, Any]:
    """Items, traces and an exclusion count for one split, from a folder of pinned files."""
    items: dict[str, dict[str, Any]] = {}
    dropped: dict[str, int] = {}

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    for category in CATEGORIES:
        for row in read_jsonl(source / "questions" / f"BFCL_v3_{category}.json"):
            if split_of(row["id"]) != split:
                continue
            turns = row["question"]
            if len(turns) != 1 or len(turns[0]) != 1 or turns[0][0]["role"] != "user":
                drop("question_not_one_user_turn")
                continue
            items[row["id"]] = {
                "category": category,
                "item_id": row["id"],
                "question": turns[0][0]["content"],
                "tools": row["function"],
            }
    traces = []
    for generator in GENERATORS:
        for category in CATEGORIES:
            base = source / "results" / SNAPSHOT
            results = read_jsonl(base / "result" / generator / f"BFCL_v3_{category}_result.json")
            scores = read_jsonl(base / "score" / generator / f"BFCL_v3_{category}_score.json")
            failed = {row["id"]: row for row in scores if "id" in row}
            for row in results:
                item = items.get(row["id"])
                if item is None:
                    continue
                score_row = failed.get(row["id"])
                if score_row is not None and score_row.get("prompt", {}).get("question") != [
                    [{"role": "user", "content": item["question"]}]
                ]:
                    drop("score_prompt_differs_from_question_file")
                    continue
                calls = decode_calls(row["result"])
                if calls is None:
                    drop("result_is_not_calls")
                    continue
                if len(calls) != 1:
                    drop("call_count_is_not_one")
                    continue
                call = calls[0]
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
                        drop("decode_differs_from_published_decode")
                        continue
                label = label_of(score_row, call, item["tools"])
                if label.startswith("excluded:"):
                    drop(label)
                    continue
                blob = json.dumps([item["question"], item["tools"], call], sort_keys=True)
                if EMAIL.search(blob):
                    drop("email_shaped_string")
                    continue
                traces.append(
                    {
                        "call": call,
                        "checker_error_type": None
                        if score_row is None
                        else score_row["error_type"],
                        "generator": generator,
                        "item_id": row["id"],
                        "label": label,
                        "trace_id": f"{row['id']}|{generator}",
                    }
                )
    used = {trace["item_id"] for trace in traces}
    kept = [items[key] for key in sorted(items, key=_id_key) if key in used]
    traces.sort(key=lambda trace: (_id_key(trace["item_id"]), GENERATORS.index(trace["generator"])))
    return {"dropped": dict(sorted(dropped.items())), "items": kept, "traces": traces}


def _same(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True, default=str) == json.dumps(
        right, sort_keys=True, default=str
    )


def _id_key(item_id: str) -> tuple[str, int]:
    head, _, tail = item_id.rpartition("_")
    return (head, int(tail))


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
    import argparse

    parser = argparse.ArgumentParser(prog="proctor_forge.external")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("evidence/external13"))
    parser.add_argument("--split", action="append", choices=("dev", "eval"))
    parser.add_argument("--check", action="store_true", help="compare with --out, write nothing")
    args = parser.parse_args(argv)
    for split in args.split or ["dev", "eval"]:
        frame = build(args.source, split)
        if not args.check:
            print(split, write(frame, args.out / split))
            continue
        import tempfile

        with tempfile.TemporaryDirectory() as scratch:
            write(frame, Path(scratch))
            for name in ("items.jsonl", "traces.jsonl", "dropped.json"):
                if (Path(scratch) / name).read_bytes() != (args.out / split / name).read_bytes():
                    raise SystemExit(f"{split}/{name} does not rebuild from {args.source}")
        print(f"{split}: rebuilds byte for byte")


if __name__ == "__main__":
    main()
