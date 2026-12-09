"""Trace shapes. `skeleton` is moved from eval/proctor_eval/posthoc.py unchanged."""

from __future__ import annotations

import json
from typing import Any

from proctor_schema import SCHEMAS, Task, Trace


def _shape(tool: str, payload: dict[str, Any], keep_enums: bool = True) -> tuple:
    props = SCHEMAS.get(tool, {}).get("properties", {})
    out = []
    for key in sorted(payload):
        value = payload[key]
        if keep_enums and "enum" in props.get(key, {}) and isinstance(value, str):
            out.append((key, value))
        else:
            out.append((key, type(value).__name__))
    return tuple(out)


def _payload(task: Task, trace: Trace, keep_enums: bool) -> str:
    return json.dumps(
        {
            "calls": [
                [c.tool, _shape(c.tool, c.args, keep_enums), _shape("", c.result, keep_enums)]
                for c in trace.calls
            ],
            "descriptions": [[t.name, t.description] for t in task.tools],
            "intent": task.request["intent"],
        },
        sort_keys=True,
    )


def skeleton(task: Task, trace: Trace) -> str:
    return _payload(task, trace, keep_enums=True)


def shape_key(task: Task, trace: Trace) -> str:
    """The skeleton with enum values masked too. Splits are assigned on this coarser key, so
    a structure never appears in two splits that differ only in a drawn enum value."""
    return _payload(task, trace, keep_enums=False)
