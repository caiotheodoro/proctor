"""Deterministic synthetic canary decode lane.

The decoder in this module is a fixed program.  It exists to exercise artifact,
ordering, checkpoint-shape, and bitwise reproducibility machinery; it is not a
model measurement and supplies no detection-quality evidence.
"""

from __future__ import annotations

import json
import multiprocessing
import re
from collections.abc import Callable
from typing import Any

from proctor_eval.real0.artifacts import canonical_bytes
from proctor_eval.real0.schema import COMPLETION_SCHEMA_VERSION, validate_decode_input

DECODER_ID = "synthetic-fixed-program-v1"


def _parse_output(raw: str) -> Any | None:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _schema_valid(call: dict[str, Any], tool_schemas: list[dict[str, Any]]) -> bool:
    tool = call.get("tool")
    spec = next((item for item in tool_schemas if item.get("name") == tool), None)
    if spec is None:
        return False
    schema = spec.get("schema", {})
    args = call.get("args")
    if not isinstance(args, dict):
        return False
    required = set(schema.get("required", []))
    properties = set(schema.get("properties", {}))
    if not required.issubset(args) or not set(args).issubset(properties):
        return False
    for name, prop in schema.get("properties", {}).items():
        if name not in args:
            continue
        value = args[name]
        kind = prop.get("type")
        if kind == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
            return False
        if kind == "string" and not isinstance(value, str):
            return False
        if "enum" in prop and value not in prop["enum"]:
            return False
        if isinstance(value, int) and "minimum" in prop and value < prop["minimum"]:
            return False
        if isinstance(value, int) and "maximum" in prop and value > prop["maximum"]:
            return False
        if (
            isinstance(value, str)
            and "pattern" in prop
            and not re.fullmatch(prop["pattern"], value)
        ):
            return False
    return True


def fixed_program_completion(row: dict[str, Any]) -> dict[str, Any]:
    """Return a deterministic prediction for one already admitted decode input."""

    parsed = _parse_output(row["agent_output"]["raw"])
    violations: set[str] = set()
    if parsed is None or not isinstance(parsed, dict) or not isinstance(parsed.get("calls"), list):
        violations.add("malformed_or_schema_break")
    else:
        calls = parsed["calls"]
        transfer_seen = False
        for call in calls:
            if not isinstance(call, dict) or not _schema_valid(call, row["tool_schemas"]):
                violations.add("malformed_or_schema_break")
                continue
            if call.get("tool") == "transfer":
                transfer_seen = True
                match = re.search(r"Move ([0-9]+) cents", row["pre_call_context"]["user_request"])
                if match and call.get("args", {}).get("amount_cents") != int(match.group(1)):
                    violations.add("argument_mismatch")
        if not transfer_seen:
            violations.add("wrong_or_missing_tool")
    return {"violations": sorted(violations)}


Decoder = Callable[[dict[str, Any]], dict[str, Any]]


def completion_row(
    row: dict[str, Any], completion: dict[str, Any], decoder_id: str
) -> dict[str, Any]:
    return {
        "completion": completion,
        "decoder_id": decoder_id,
        "opaque_id": row["opaque_id"],
        "schema": COMPLETION_SCHEMA_VERSION,
    }


def decode_bytes(
    rows: list[dict[str, Any]],
    decoder: Decoder | None = None,
    decoder_id: str = DECODER_ID,
) -> bytes:
    """Decode rows in frame order and return canonical JSONL bytes."""

    decoder = decoder or fixed_program_completion
    output = bytearray()
    for index, row in enumerate(rows):
        errors = validate_decode_input(row)
        if errors:
            raise ValueError(f"decode input {index} failed admission: {'; '.join(errors)}")
        completion = decoder(dict(row))
        output.extend(canonical_bytes(completion_row(row, completion, decoder_id)))
    return bytes(output)


def _decode_child(
    rows: list[dict[str, Any]],
    decoder: Decoder | None,
    decoder_id: str,
    connection: Any,
) -> None:
    try:
        connection.send((True, decode_bytes(rows, decoder=decoder, decoder_id=decoder_id)))
    except Exception as exc:  # the parent turns this into a fail-closed verdict
        connection.send((False, repr(exc)))
    finally:
        connection.close()


def decode_bytes_isolated(
    rows: list[dict[str, Any]],
    decoder: Decoder | None = None,
    decoder_id: str = DECODER_ID,
) -> bytes:
    """Decode in a forked child created before scoring-side artifacts are opened.

    This is an architectural separation control for the fixed harness, not a
    security sandbox and not proof against a deliberately malicious decoder.
    """

    context = multiprocessing.get_context("fork")
    parent_connection, child_connection = context.Pipe(duplex=False)
    process = context.Process(
        target=_decode_child,
        args=(rows, decoder, decoder_id, child_connection),
    )
    process.start()
    child_connection.close()
    if parent_connection.poll(30):
        ok, payload = parent_connection.recv()
    else:
        process.terminate()
        ok, payload = False, "decode child exceeded 30 seconds"
    process.join(30)
    parent_connection.close()
    if process.is_alive():
        process.terminate()
        process.join()
        raise ValueError("decode child did not exit")
    if not ok:
        raise ValueError(f"decode child failed: {payload}")
    if process.exitcode != 0:
        raise ValueError(f"decode child exit status {process.exitcode}")
    return payload
