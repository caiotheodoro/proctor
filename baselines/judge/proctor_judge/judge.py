"""Judge arm. The model observes. Code parses. Unparseable text is an empty prediction."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol

from proctor_eval.evidence import EvidenceShapeError, validate_violation_object_shape
from proctor_eval.strict_json import StrictJSONError, strict_json_loads
from proctor_schema import JUDGE_MODEL, JUDGE_SYSTEM, Task, Trace, Violation, canonical_json


class Transport(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


class StubTransport:
    def __init__(self, text: str) -> None:
        self.text = text
        self.messages: list[dict[str, str]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.messages = messages
        return self.text


class LiveTransport:
    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def complete(self, messages: list[dict[str, str]]) -> str:
        body = json.dumps({"messages": messages, "model": self.model, "temperature": 0}).encode()
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read().decode())
        return payload["choices"][0]["message"]["content"]


def user_message(task: Task, trace: Trace) -> str:
    return canonical_json(
        {
            "fixture": task.fixture,
            "request": task.request,
            "tools": [tool.model_dump(mode="json") for tool in task.tools],
            "trace": trace.model_dump(mode="json"),
        }
    )


def parse_completion(text: str) -> tuple[list[Violation], bool]:
    """Parse one completion under the shared strict canonical JSON authority.

    Duplicate object members and nonstandard JSON constants are strict-canonical
    corruption: they fail closed instead of becoming parser-order-dependent
    values or ordinary parse misses.  Other text that is not the registered
    shape remains the frozen no-repair empty prediction.
    """
    try:
        data = strict_json_loads(text)
    except StrictJSONError:
        raise
    except (ValueError, json.JSONDecodeError):
        return [], True
    try:
        items = data["violations"]
        if not isinstance(items, list):
            return [], True
        return [
            Violation.model_validate(validate_violation_object_shape(item, "completion"))
            for item in items
        ], False
    except EvidenceShapeError:
        raise
    except (KeyError, TypeError, ValueError):
        return [], True


def messages_for(task: Task, trace: Trace) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user_message(task, trace)},
    ]


def judge(task: Task, trace: Trace, transport: Transport) -> tuple[list[Violation], bool]:
    return parse_completion(transport.complete(messages_for(task, trace)))


def live_from_env() -> tuple[LiveTransport, str, bool]:
    base = os.environ.get("PROCTOR_JUDGE_BASE_URL", "")
    if not base:
        raise RuntimeError("PROCTOR_JUDGE_BASE_URL is unset")
    model = os.environ.get("PROCTOR_JUDGE_MODEL") or JUDGE_MODEL
    override = "PROCTOR_JUDGE_MODEL" in os.environ and os.environ["PROCTOR_JUDGE_MODEL"] != ""
    if os.environ.get("PROCTOR_JUDGE_MODEL") == JUDGE_MODEL:
        override = False
    return LiveTransport(base, os.environ.get("PROCTOR_JUDGE_API_KEY", ""), model), model, override
