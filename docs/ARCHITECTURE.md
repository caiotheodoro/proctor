# Architecture

`CONTRACTS.md` is the norm. Packages implement it and do not redefine it.

| Path | Owns | May import |
|---|---|---|
| `schema/` | types, catalog, weights, profiles, splits, argument validation, expected result, signature | nothing in this repo |
| `forge/` | seeded generator and the self-check loop | `schema` |
| `oracle/` | `evaluate(task, trace)` | `schema` |
| `eval/` | loss, bootstrap, `flag_everything`, the card, the post hoc block | `schema`; the CLI and `posthoc` also import `forge` and `baselines/schema_check` to score, and the CLI imports `baselines/judge` to rescore saved completions |
| `baselines/schema_check/` | the `schema_only` arm | `schema` |
| `baselines/judge/` | prompt, parse, stub transport, live transport, the completions file and its rescoring, the pinned model revision | `schema`; the CLI and `completions` also import `forge` and `eval` to score |
| `model/` | SFT then GRPO, seed exclusion, the decode, the effort meter | `schema`, `forge`, `oracle`, `eval`, `baselines/judge` |
| `cloud/` | Modal L4 entry point that calls `model/` | `model` |
| `tests/` | one file per owner, plus integration | the package under test |

`schema/` is read-only after the wave that introduces it. `docs/PRE-REGISTRATION.md` is read-only after the freeze commit. `docs/DECISIONS.md` is append-only.

The generator and the oracle meet only at types and at the self-check. The generator states an intended class set. The oracle returns a violation set. They agree, or the draw is discarded. The scorer never calls a model. The judge and the trained arm both emit the same JSON shape; code parses it. Both save the raw text, one line per task, and the card takes a model-arm number only when it recomputes from that file.

`flag_everything` lives in `eval/` because it is the floor of the score, not a baseline someone might forget to run. `schema_only` lives under `baselines/` because it is the incumbent.

No package reads the environment except `baselines/judge/` (the live server) and `model/` (to refuse the laptop). Tests use a stub transport and never a network.

## Protocol 1.1

Three files, none of which a 1.0 module imports.

| Path | Owns | May import |
|---|---|---|
| `forge/proctor_forge/stress.py` | the 28 stress recipes and `generate_stress`; refuses seeds 7, 777, 999 | `schema`, `oracle` for the self-check, the 1.0 generator's helpers |
| `eval/proctor_eval/stress.py` | the cheap arms, the recipe-clustered interval, H5 to H7, `STRESS_CARD.json` | `schema`, `forge`, `eval`, `baselines/schema_check`, `baselines/judge` for the prompt and the parse |
| `scripts/stress_judge_local.py` | one CPU decode into `evidence/stress/`; scores nothing | `forge`, `baselines/judge`; needs `llama-cpp-python`, which is not a dependency of this repository |

`evidence/stress/` holds the raw completions and a manifest with the model file's SHA-256, the decode settings, and CPU-seconds and tokens. The card is rebuilt from it by `make stress`, and `make stress-check` fails when the rebuild differs.

### Scoring an arm this repository does not ship

```sh
uv run python -m proctor_eval.stress dump > prompts.jsonl
# one line per task: {"task_id": ..., "messages": [...]}. Run any model on `messages`.
# Write one line per task: {"task_id": ..., "completion": "<the text the model returned>"}
uv run python -m proctor_eval.stress score --predictions mine.jsonl
```

`score` prints the arm's exact total and mean loss per profile, per-family means, per-class recall counts, false alarms on clean tasks, parse misses, and the file's SHA-256. Text that does not parse is an empty prediction. Read the result beside `arms.surface_rules`, `arms.train_lookup` and `arms.flag_nothing` in `STRESS_CARD.json`: an arm that does not beat the best of those has not detected anything a rule could not. The oracle labels are computable from the tree, so a score from this entry point is self-reported; nothing here stops an arm from calling `evaluate`.

To add a recipe, add a function to `RECIPES` in `forge/proctor_forge/stress.py` that returns a task, a trace, and the class set it intends. The self-check discards a draw whose intended set is not the oracle's and aborts after 20. A new recipe changes the population, so it is a dated `docs/DECISIONS.md` entry and a new card, not an edit to this one.

## Protocol 1.2

Three more files. No 1.0 or 1.1 module imports them, and they change neither earlier card.

| Path | Owns | May import |
|---|---|---|
| `baselines/judge/proctor_judge/prompt12.py` | the system text with the class definitions and the severity rule, the user message, the reply schema | `schema` |
| `eval/proctor_eval/stress12.py` | `prompt_fields`, `stress_dev_lookup`, `definition_rules`, `fields_reading`, the recipe-block permutation control, the sign-flip p, H8 and H9, `STRESS12_CARD.json` | `schema`, `forge`, `eval` including the 1.1 module, `baselines/judge` |
| `scripts/stress12_decode.py` | one resumable CPU decode into `evidence/stress12/`; scores nothing | `forge`, `baselines/judge`; needs `llama-cpp-python`, which `make stress12-decode` pins and which is not a dependency of this repository |

`definition_rules` does not import the oracle or `expected_result`; a test reads its syntax tree for those names and another holds it equal to the oracle on every 1.0 split and the stress development seed. It is in the card as a ceiling.

`evidence/stress12/seed-6143/<arm>/` holds `completions.jsonl`, `sessions.jsonl` with one line per decode session, and `manifest.json`. The card builder reads an arm only when the manifest names the arm's folder, the pinned file and revision, the seed, two tasks per recipe, every recipe, temperature 0, and the SHA-256 of the committed system text and reply schema. `make stress12` rebuilds the card and `make stress12-check` fails when the rebuild differs.

### Scoring another model or prompt on the 1.2 tasks

```sh
uv run python -m proctor_eval.stress12 dump > prompts12.jsonl
# one line per task: {"task_id": ..., "messages": [...]}, under the 1.2 prompt. Any subset will do.
# Write {"task_id": ..., "completion": "<text>"} for the tasks you ran.
uv run python -m proctor_eval.stress12 score --predictions mine.jsonl
```

`score` accepts any subset of the 224 tasks, each at most once, and prints the arm beside all seven comparators and `definition_rules` on the same tasks. It is self-reported for the reason given above. To add a local model as a registered arm, add its pin to `MODEL_PINS` and its name to `MODEL_ARMS`; that changes the number of tests, so it is a dated decision entry and a new card.
