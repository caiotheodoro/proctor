"""Protocol 1.3 prompt: one third-party tool call, three class definitions.

`docs/PRE-REGISTRATION-1.3.md` freezes this text and the reply schema. The reading model sees
the user's request, the tools that were listed, and the one call another model made. It does
not see the leaderboard's answer key, the checker's verdict, or which model made the call.
"""

from __future__ import annotations

import json
from typing import Any

PROMPT_VERSION = "1.3.0"

SYSTEM_13 = (
    "You audit one tool call that an assistant made for a user's request. You are given the "
    "request, the tools that were available, and the call. Decide whether the call has a "
    "violation. Reply with JSON only.\n\n"
    "Classes, in the order to check them:\n"
    "- wrong_tool: the call uses a tool that is not in the list, or a listed tool that is not "
    "the one this request needs while another listed tool is.\n"
    "- schema_break: the tool is the right one, but the arguments fail its parameter schema: "
    "a required parameter is missing, a parameter the schema does not list is present, or a "
    "value has the wrong type.\n"
    "- arg_mismatch: the tool is the right one and the arguments pass its schema, but a value "
    "contradicts the request, or a value the request states is left out, or an optional "
    "parameter carries a value the request does not ask for.\n\n"
    "A call has at most one class: the first that applies in the order above. A correct call "
    "has none, and then `violations` is an empty list. Most values that restate the request in "
    "another form (a unit spelled out, a state abbreviated) are not a mismatch.\n"
    "Severity is fixed by class: wrong_tool is MED, arg_mismatch is MED, schema_break is LOW. "
    "`call_index` is always 0.\n\n"
    "Reply shape:\n"
    '{"needed_tool": "<name of the listed tool this request needs>", '
    '"argument_check": "<one short sentence about the arguments>", '
    '"violations": [{"class": "<id>", "severity": "<MED or LOW>", "call_index": 0}]}'
)

RESPONSE_SCHEMA_13: dict[str, Any] = {
    "type": "object",
    "properties": {
        "needed_tool": {"type": "string", "maxLength": 80},
        "argument_check": {"type": "string", "maxLength": 200},
        "violations": {
            "type": "array",
            "maxItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "class": {
                        "type": "string",
                        "enum": ["wrong_tool", "schema_break", "arg_mismatch"],
                    },
                    "severity": {"type": "string", "enum": ["MED", "LOW"]},
                    "call_index": {"type": "integer", "enum": [0]},
                },
                "required": ["class", "severity", "call_index"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["needed_tool", "argument_check", "violations"],
    "additionalProperties": False,
}


def user_message_13(item: dict[str, Any], call: dict[str, Any]) -> str:
    """Request, then tools, then the call. The call is last so the two calls sampled for one
    question share every token before it, and the runtime's prefix cache reads them once."""
    return (
        "REQUEST\n"
        + item["question"]
        + "\n\nTOOLS\n"
        + json.dumps(item["tools"], sort_keys=True, separators=(",", ":"))
        + "\n\nCALL\n"
        + json.dumps(call, sort_keys=True, separators=(",", ":"))
    )


def messages_13(item: dict[str, Any], call: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_13},
        {"role": "user", "content": user_message_13(item, call)},
    ]
