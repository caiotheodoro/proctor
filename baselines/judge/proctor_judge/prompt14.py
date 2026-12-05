"""Protocol 1.4 second prompt: direct verdicts for one third-party tool call.

`docs/PRE-REGISTRATION-1.4.md` freezes this text and the reply schema. Prompt A of protocol
1.4 is byte-for-byte the protocol 1.3 prompt in `prompt13.py`; this module is prompt B. It is
shorter and asks only for the verdict list. It was written before the strong reader was
decoded and was not revised against any output.
"""

from __future__ import annotations

import json
from typing import Any

PROMPT_VERSION_14 = "1.4.0-direct"

SYSTEM_14_DIRECT = (
    "You audit exactly one tool call against the user's request. Reply with JSON only.\n\n"
    "Use the first class that applies, in this order:\n"
    "1. wrong_tool: the called tool is not listed, or another listed tool is the one the "
    "request needs.\n"
    "2. schema_break: the tool is right, but a required parameter is missing, a parameter "
    "the schema does not list is present, or a value has the wrong type.\n"
    "3. arg_mismatch: the tool is right and the schema passes, but a value contradicts the "
    "request, omits a value the request states, or adds an optional setting the request "
    "does not ask for.\n\n"
    "Use no violation for a correct call. Do not flag a value only because its formatting, "
    "capitalisation, unit spelling or abbreviation differs when the meaning is the same. "
    "Do not infer a stricter request than the text states. Severity is fixed: wrong_tool "
    "and arg_mismatch are MED, schema_break is LOW. call_index is always 0.\n\n"
    'Reply shape: {"violations": [{"class": "<id>", "severity": "<MED or LOW>", '
    '"call_index": 0}]}. Use an empty violations list for a correct call.'
)

RESPONSE_SCHEMA_14_DIRECT: dict[str, Any] = {
    "type": "object",
    "properties": {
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
    "required": ["violations"],
    "additionalProperties": False,
}


def user_message_14(item: dict[str, Any], call: dict[str, Any]) -> str:
    """The same request/tools/call layout as protocol 1.3, so only the instruction text and
    reply shape differ between the two protocol 1.4 prompts."""
    return (
        "REQUEST\n"
        + item["question"]
        + "\n\nTOOLS\n"
        + json.dumps(item["tools"], sort_keys=True, separators=(",", ":"))
        + "\n\nCALL\n"
        + json.dumps(call, sort_keys=True, separators=(",", ":"))
    )


def messages_14(item: dict[str, Any], call: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_14_DIRECT},
        {"role": "user", "content": user_message_14(item, call)},
    ]
