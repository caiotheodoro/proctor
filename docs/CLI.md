# Console interface

`proctor` is the versioned top-level console entry point installed with the Python package.
It is a reusability surface over the existing self-reported dump/score interfaces. It is not a
measurement lane: it never calls a model, writes no card, writes nothing under a workspace's
`evidence/`, and does not admit or reject registered evidence.

The package version and CLI version are both `0.2.0` for this additive interface.

```sh
proctor --version
proctor lanes
```

## Install

From a checkout:

```sh
uv sync --group dev
uv run proctor --help
```

As a wheel, with the dependency resolver allowed to install the package dependencies:

```sh
uv build --wheel --out-dir /tmp/proctor-dist
uv venv /tmp/proctor-wheel-venv
uv pip install --python /tmp/proctor-wheel-venv/bin/python /tmp/proctor-dist/proctor-0.2.0-py3-none-any.whl
/tmp/proctor-wheel-venv/bin/proctor --help
```

A wheel installation does not contain the repository evidence. Commands that read a frozen
frame therefore require an explicit checkout path:

```sh
proctor dump external13 --workspace /path/to/proctor --output /tmp/prompts13.jsonl
```

## Normalized command shape

Every exposed lane uses the same command shape:

```sh
proctor dump LANE --workspace WORKSPACE --output ROWS.jsonl [--force]
proctor score LANE --workspace WORKSPACE --predictions PREDICTIONS.jsonl --output SCORE.json [--force]
```

`dump` writes lane-native JSONL rows. `score` reads lane-native prediction JSONL and writes a
JSON envelope with format `proctor.score-result.v1`, the lane, protocol label, prediction-file
SHA-256, a self-report status string, and the unchanged lane-specific scorer result. The row
schema and scorer semantics are the protocol modules' existing semantics; this command shape
does not normalize away their differences. Prediction bytes nevertheless enter through the
shared strict evidence-admission layer: duplicate JSON object members at any depth, blank or
foreign rows, missing/extra row keys, symlinked prediction files, wrong exact JSON scalar types,
and repeated violation-array entries fail closed rather than being repaired or order-dependently
folded. An unparseable completion in the historical no-repair sense remains an empty prediction;
canonical strict corruption is not converted into one.

`proctor lanes` prints the supported lanes and row keys as JSON:

| Lane | Dump row | Prediction row | Subset scoring |
|---|---|---|---|
| `stress` | `task_id`, `messages` | `task_id`, `completion` | no |
| `stress12` | `task_id`, `messages` | `task_id`, `completion` | yes |
| `external13` | `task_id`, `request`, `tools`, `call` | `task_id`, `violations` | yes |
| `external14` | `task_id`, `request`, `tools`, `call` | `task_id`, `violations` | yes |

Protocols 1.0, 1.5 and 1.6 are deliberately not exposed. The base lane has no existing
outside-arm dump/score entry point; protocol 1.5 has labelless frozen decode tasks but no
outside-arm scorer in its frozen surface; protocol 1.6 is read-only. Adding any of those here
would be a protocol-surface change rather than packaging.

Existing module entry points remain supported. The console command is additive and does not
replace the card/check commands in the protocol modules.

## Lane options

`stress` and `stress12` accept `--seed`; the default is the frozen evaluation seed of the
corresponding module. `external13` accepts `--split dev|eval` and `--sample`. `external14`
accepts `--blind --map-out PATH` for the existing procedural blind export, and `score` accepts
`--blind-map PATH`. Options belonging to another lane are rejected.

Outputs must be explicit. An existing output is not replaced unless `--force` is present. The
command refuses output paths under `workspace/evidence` and refuses the measurement-card file
names at the workspace root.

## Minimal provider example

`examples/providers/no_findings.py` is a complete provider with no proctor import. It reads a
dump file, emits an empty prediction for each `task_id`, and writes prediction JSONL. It is an
adapter example, not a registered arm and not measurement evidence.

```sh
proctor dump stress12 --workspace /path/to/proctor --output /tmp/prompts12.jsonl
python examples/providers/no_findings.py \
  --input /tmp/prompts12.jsonl \
  --output /tmp/predictions12.jsonl \
  --prediction-format completion
proctor score stress12 \
  --workspace /path/to/proctor \
  --predictions /tmp/predictions12.jsonl \
  --output /tmp/score12.json
```

Use `--prediction-format violations` for `external13` and `external14`. Because `stress` scoring
requires the full ordered population, the example is useful there only when given the complete
dump.
