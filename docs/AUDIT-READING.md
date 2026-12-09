# Audit reading instructions

You are a reader, identified only by a role such as `reader-a` or `reader-b`. Do not write your name, employer or email in a label file.

## What you judge

For protocols 1.4 and 1.5, judge whether the call fits the request and schema. Use exactly one of:

- `clean` — the call fits the request and schema.
- `wrong_tool` — the required tool did not run, or the wrong tool ran.
- `schema_break` — an argument breaks the tool schema.
- `arg_mismatch` — the tool is right but an argument does not fit the request.
- `unclear` — the case does not give enough evidence.

For protocol 2.0, use the six violation classes in `CONTRACTS.md` plus `unclear`. A label is the set of `(class, call_index)` pairs you find, or `unclear`.

## Blinding rules

Open only the assigned `cases.jsonl` and this file while labelling. Do not open the README, a protocol card, any completion file, any answer key, any gold violation set, or the other reader's labels. Do not use a model or agent to draft, check, explain or revise labels. Agent-written labels never count as the registered human audit.

## Destination files and format

Write exactly one of these files, according to the protocol you were assigned:

- Protocol 1.4: `evidence/external14/audit/human_labels.jsonl`
- Protocol 1.5: `evidence/external15/audit/labels.jsonl`

These are distinct destinations. Do not write protocol 1.4 human labels into `evidence/external14/audit/labels.jsonl`: that existing file is the historical implementation-agent audit, is not human input, and is never admitted as the registered human audit. Copying or editing that agent file does not turn it into human input.

Protocols 1.4 and 1.5 use one JSON object per line, one line per case:

```json
{"case_id":"audit-example","audit_label":"clean","rationale":"the call fits the request and schema","reader":"reader-a","reader_kind":"human"}
```

Every case id must appear exactly once. The rationale must be your own short reason. `reader` is required and is a role id only, shaped like `reader-a` or `reader-b`; it must never be your name, employer, email address, or another personal identity. Exactly one distinct reader role must cover the whole protocol 1.4 or 1.5 file. `reader_kind` must be `human` on every row.

Protocol 2.0 uses separate `reader_a.jsonl` and `reader_b.jsonl` files. Readers work independently and commit their own files after the blinded cases are committed.
