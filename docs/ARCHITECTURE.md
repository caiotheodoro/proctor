# Architecture

`CONTRACTS.md` is the norm. Packages implement it and do not redefine it.

| Path | Owns | May import |
|---|---|---|
| `schema/` | types, catalog, weights, profiles, splits, argument validation, expected result, signature | nothing in this repo |
| `forge/` | seeded generator and the self-check loop | `schema` |
| `oracle/` | `evaluate(task, trace)` | `schema` |
| `eval/` | loss, strict evidence admission, bootstrap, `flag_everything`, the card, the post hoc block | `schema`; the CLI and `posthoc` also import `forge` and `baselines/schema_check` to score, and the CLI imports `baselines/judge` to rescore saved completions |
| `baselines/schema_check/` | the `schema_only` arm | `schema` |
| `baselines/judge/` | prompt, parse, stub transport, live transport, the completions file and its rescoring, the pinned model revision | `schema`; the CLI and `completions` also import `forge` and `eval` to score |
| `model/` | SFT then GRPO, seed exclusion, the decode, the effort meter | `schema`, `forge`, `oracle`, `eval`, `baselines/judge` |
| `cloud/` | Modal L4 entry point that calls `model/` | `model` |
| `cli/` | the versioned read-only `proctor` console interface for self-reported dump/score workflows | `eval`, `baselines/judge` |
| `examples/` | provider examples that demonstrate the external adapter boundary | nothing in this repo |
| `tests/` | one file per owner, plus integration | the package under test |

`schema/` is read-only after the wave that introduces it. `docs/PRE-REGISTRATION.md` is read-only after the freeze commit. `docs/DECISIONS.md` is append-only.

The generator and the oracle meet only at types and at the self-check. The generator states an intended class set. The oracle returns a violation set. They agree, or the draw is discarded. The scorer never calls a model. The judge and the trained arm both emit the same JSON shape; code parses it. Both save the raw text, one line per task, and the card takes a model-arm number only when it recomputes from that file.

`flag_everything` lives in `eval/` because it is the floor of the score, not a baseline someone might forget to run. `schema_only` lives under `baselines/` because it is the incumbent.

No package reads the environment except `baselines/judge/` (the live server) and `model/` (to refuse the laptop). Tests use a stub transport and never a network.

## Strict evidence admission

`proctor_eval.strict_json` is the one byte-admission algebra for repository evidence. It uses
pair-preserving JSON object construction so a duplicate object member at any depth raises
`StrictJSONError`; there is no last-key-wins state from which arithmetic could depend on byte
order. It also rejects nonstandard `NaN` and infinity constants. `strict_json_lines` preserves
those failures with row context and treats blank rows as foreign evidence rather than skipping
them.

`proctor_eval.evidence` is the owner of evidence-file admission. It requires ordinary regular
files rather than symlink/path substitution, exact JSONL row shapes, exact JSON scalar types,
and exact violation object keys (`class`, `severity`, `call_index`) before semantic enum
validation. A JSON integer therefore cannot arrive through a float, Boolean, or string and be
coerced into an integer by the model layer. The reader never drops an extra key or repairs a
missing key.

`proctor_eval.evidence_manifests` owns the exact evidence-container inventory for the public
model-evidence builders. Protocol 1.1/1.2 manifests admit only their registered top-level keys
and exact nested `model`, `decoding`, `effort`, `prompt`, host and runtime shapes; protocol-1.2
session rows have exactly their registered six fields. Protocol 1.3, 1.4 and 1.5 admission uses
the same exact-key/exact-type algebra for manifests, session provenance, reconciliation objects,
run metadata and frame hashes, including the explicitly versioned legacy protocol-1.4 session
variants and the byte-pinned non-registered protocol-1.5 artifact shape. A foreign key, a missing
registered key, or JSON type confusion (`1`, `1.0`, `true`, and strings are distinct) fails
admission before the manifest can propagate into a card. Protocol-1.2 completions are admitted
against the frozen response schema before either the registered violation reading or
`fields_reading`; sensitivity regeneration uses the same admission. Protocol 1.3, 1.4 and 1.5
completion evidence is likewise admitted against the exact frozen response schema of its prompt
arm before violation reading, hosted comparison or robustness rescoring. In each lane,
wrong-shape non-corrupt JSON is the frozen no-repair empty prediction, while duplicate object
members remain strict-canonical corruption.

`proctor_eval.score.task_loss` is the strict public scoring algebra. Duplicate violation match
keys in either gold or prediction evidence fail closed; they are not deduplicated, first-key or
last-key folded, or otherwise laundered. `_legacy_task_loss` retains the historical last-key-wins
implementation only because committed protocol-1.1/1.2 evidence contains repeated array entries
and the frozen cards must remain byte-regenerable. That function is reachable only inside the
private frozen-byte regeneration lanes below and through no public prediction or builder input.

Public surfaces routed through this admission layer are the protocol-1.1 `stress` builder and
scorer, protocol-1.2 `stress12` builder/scorer/CLI lane, protocol-1.3/1.4 direct prediction
scorers, the external13/14 evidence loaders and card builders, external15 admission/scoring,
audit and robustness card readers, and the top-level `proctor score` CLI. Fetch/decode
operational scripts use strict row parsing for checkpoints and resumes. Protocol-2.0 completion
rows also enter through strict `read_completions`; its pre-freeze manifest/planning-audit JSON
readers are a governed exclusion because the committed population-envelope artifact byte-pins
those source files' hashes and they are not a public prediction-scoring lane. That exclusion is
for provenance/planning metadata only: violation losses still use the strict shared algebra.
Publisher, figure, external16 feasibility, and forge-only scripts are also exclusions: they do
not admit scorer evidence and do not compute violation losses. They are not a semantics
boundary. Copying an already admitted in-memory object with `json.loads(json.dumps(...))` is
serialization round-tripping, not fresh byte admission.

Public builder functions still accept caller-selected evidence so controls and negative tests can
exercise the strict algebra, but they never use `_legacy_task_loss`. Frozen-card regeneration is
a different, private operation: `stress._build_for_frozen_bytes()`,
`stress12._build_for_frozen_bytes()`, and `sensitivity12.build()` take no evidence argument. They
verify compile-time SHA-256 pins for every committed completion/manifest input (and the pinned
stress12 card for sensitivity) before reading it, then use legacy arithmetic only to reproduce
historical bytes. They cannot accept substituted evidence. The shared internal builders also
refuse the legacy arithmetic functions unless the seed and evidence path are exactly the pinned
frozen constants, so the compatibility implementation is not a caller-selectable laundering
surface. Frozen evidence, cards, outcomes, and registered controls are not rewritten by this
architecture.

The console interface is documented in `docs/CLI.md`. It is additive packaging only: card
creation, evidence admission, inference and protocol-specific check commands remain in the
owning protocol modules.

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

## Protocol 1.3

The first population this repository did not write. No earlier module imports these files, and they change no earlier card.

| Path | Owns | May import |
|---|---|---|
| `forge/proctor_forge/external.py` | the frame builder: pinned leaderboard files in, `evidence/external13/dev` and `evidence/external13/eval` out; the split rule, the label map, the drop counts | standard library only |
| `scripts/external13_fetch.py` | downloads the files `evidence/external13/SOURCES.json` pins and checks each SHA-256 | `forge`, `eval` |
| `baselines/judge/proctor_judge/prompt13.py` | the system text, the user message, the reply schema of prompt `1.3.0` | nothing |
| `eval/proctor_eval/external13.py` | the seven cheap arms, the matched sample, H10 to H12, the second-host comparison, `EXTERNAL13_CARD.json` | `schema`, `forge`, `eval`, `baselines/judge` |
| `eval/proctor_eval/robust.py` | second readings of a paired difference: t interval, leave-one-out, other bootstrap seeds | `eval` |
| `eval/proctor_eval/sensitivity12.py` | `STRESS12_SENSITIVITY.json`, post hoc to protocol 1.2 | `forge`, `eval`, `baselines/judge` |
| `scripts/external13_decode.py` | one resumable CPU decode; scores nothing | `eval`, `baselines/judge`; needs `llama-cpp-python`, which is not a dependency of this repository |
| `.github/workflows/external13-decode.yml` | the registered decode on a hosted runner, started by a commit that changes `evidence/external13/DECODE_REQUEST.json` | |

`evidence/external13/` has one writer per folder. The frame builder writes `dev` and `eval` (`items.jsonl`, `traces.jsonl`, `dropped.json`). The hosted workflow's artifact is committed as one folder per model arm under `eval`. The second host's decode is the same folder name with `_host2` appended. The rows are derived from Apache-2.0 files; `NOTICE` names them.

### Scoring another arm on the 1.3 rows

```sh
export PYTHONPATH="$PWD/schema:$PWD/forge:$PWD/oracle:$PWD/eval:$PWD/baselines/schema_check:$PWD/baselines/judge:$PWD/model"
uv run python -m proctor_eval.external13 dump --sample > prompts13.jsonl   # the registered sample: request, tool list and call per task
uv run python -m proctor_eval.external13 dump > all13.jsonl                # every evaluation row
# Write {"task_id": ..., "violations": [{"class": ..., "severity": ..., "call_index": 0}]} per row you ran.
uv run python -m proctor_eval.external13 score mine.jsonl
```

`score` takes any subset of the evaluation rows and prints the arm beside all seven cheap arms on the same rows. It is self-reported: nothing checks which model wrote the file. A new registered arm changes the number of tests, so it is a dated decision entry and a new card.

## Protocol 1.4

The same third-party rows as protocol 1.3, a stronger pinned local reader, two prompts, fixed comparators and a prevalence-weighted estimand. No earlier module imports these files, and they change no earlier card.

| Path | Owns | May import |
|---|---|---|
| `baselines/judge/proctor_judge/prompt14.py` | the system text and reply schema of prompt `1.4.0-direct` | nothing |
| `eval/proctor_eval/audit14.py` | the deterministic blinded audit sample, strict label-file validation, agreement and rationales | `eval` |
| `eval/proctor_eval/external14.py` | the public 1.4 protocol surface, hypothesis assembly, `published`, `build` and compare-only card entry point | `schema`, `eval`, `baselines/judge` |
| `eval/proctor_eval/external14_spec.py` | registered 1.4 constants, model/prompt pins and evidence roles | `eval`, `baselines/judge` |
| `eval/proctor_eval/external14_core.py` | the exact 1.3 matched sample, prevalence weighting and weighted comparisons | `eval`, `baselines/judge` |
| `eval/proctor_eval/external14_admission.py` | registered/hosted evidence admission, model blocks, audit-subset rescoring and checkpoints | `schema`, `eval`, `baselines/judge` |
| `eval/proctor_eval/external14_hosted.py` | hosted artifact accounting, audit reading and prompt comparison | `eval`, `baselines/judge` |
| `eval/proctor_eval/external14_blind.py` | blind exports, private mapping validation and self-reported prediction scoring | `schema`, `eval` |
| `eval/proctor_eval/protocol_common.py` | byte-exact card helpers, ranking, cluster keys, prevalence weights and paired comparisons shared by external protocols and protocol 2.0 | `schema`, `eval` |
| `eval/proctor_eval/provenance.py` | session/row reconciliation and protocol-specific decoding, effort and session-provenance bounds | `eval` |
| `scripts/external14_decode.py` | one exactly resumable CPU decode per prompt arm into `evidence/external14/eval/`; scores nothing and puts no label in a prompt, but the historical harness parsed the label-bearing frame for selection/order | `eval`, `baselines/judge`; needs `llama-cpp-python` |
| `.github/workflows/external14-decode.yml` | a descriptive hosted reproduction started by `evidence/external14/DECODE_REQUEST.json`; not the registered VM decode | |

`evidence/external14/` has one writer per folder. `audit/` holds blinded cases and the deviation-labelled agent audit. `eval/<arm>/` holds raw completions, per-session resource logs and a manifest written only after all 200 rows exist. `eval/<arm>_hosted/` holds the separate strict descriptive hosted artifact, when one exists. The card builder refuses a folder whose manifest, model pin or actual file hash, prompt hash, frame hash, frozen decode parameters, session provenance, effort arithmetic, session/row reconciliation, evidence role, task order or completion-file hash does not match. Registered evidence is the VM role at the frozen thread count; the hosted reproduction is a separate descriptive role at its own fixed thread count. The two disclosed p13 legacy session waivers apply only inside the registered VM role and are never inherited by hosted evidence. `hosted_run_47540116665_unadmitted/` is a byte-preserved legacy archive of artifacts that predate those bindings; it is accounted for in the card but never loaded as a strict hosted reproduction or registered evidence.

## Protocol 1.5

A fresh BFCL v4 live population, frozen before decode. No earlier module imports these files, and they change no earlier card.

| Path | Owns | May import |
|---|---|---|
| `forge/proctor_forge/external15.py` | the v4 live frame builder: pinned files in, `evidence/external15/eval` out; question/row exclusions, the narrow XML decode extension, inferred scenario/duplicate-text clusters | `forge`, standard library |
| `scripts/external15_fetch.py` | downloads the files `evidence/external15/SOURCES.json` pins and refuses any byte/hash mismatch with a structured nonzero error | `forge`, `eval` |
| `eval/proctor_eval/external15.py` | the public 1.5 protocol surface, hypothesis assembly, `published`, `build` and compare-only card entry point | `schema`, `eval`, `baselines/judge` |
| `eval/proctor_eval/external15_spec.py` | registered 1.5 constants, model/prompt pins, strict object shapes and demotion pins | `eval`, `baselines/judge` |
| `eval/proctor_eval/external15_core.py` | all-eligible-cluster pair selection, exact ratio losses, decode-task bytes and cheap pair controls | `schema`, `eval` |
| `eval/proctor_eval/strict_json.py` | duplicate-key and nonstandard-value rejecting JSON readers for evidence artifacts | standard library |
| `eval/proctor_eval/external15_integrity.py` | strict artifact scanning, parsing and evidence binding | `eval`, `baselines/judge` |
| `eval/proctor_eval/external15_admission.py` | checkpoint accounting, round-26 effort scope and model blocks | `schema`, `eval`, `baselines/judge` |
| `eval/proctor_eval/external15_support.py` | audit cases, session ordering and H15/H16 claim shaping | `eval` |
| `eval/proctor_eval/external15_unit_audit.py` | the deterministic post-hoc off-unit disclosure audit over frozen frame bytes; no resampling or outcome rescoring | `forge`, `eval` |
| `scripts/external15_decode.py` | one CPU decode per prompt arm into a scratch output outside the repository; reads only the labelless frozen `decode_tasks.jsonl` for task content, scores nothing, enforces the runtime/niceness/CPU pins, fails closed on unlogged rows, and refuses p14 until the p13 artifact is complete | `eval`, `baselines/judge`; needs `llama-cpp-python` |

`evidence/external15/` has one writer per folder. `SOURCES.json` is the pin manifest. `evidence/external15/eval/items.jsonl`, `evidence/external15/eval/traces.jsonl` and `evidence/external15/eval/dropped.json` are the frozen scoring frame. `evidence/external15/unit_audit.json` is a derived post-hoc disclosure artifact written only by `python -m proctor_eval.external15_unit_audit write`; it does not rewrite the frozen frame and carries no outcome evidence. `evidence/external15/eval/decode_tasks.jsonl` is the labelless frozen decode input: exactly task id, request, tools and call in fixed order. During any future inference those bytes are read-only input and output goes outside the repository, so sessions can be bound to a clean tree at one constant git HEAD on one host. A finished scratch artifact is copied to `eval/<arm>/` only after inference ends; that folder holds raw completions, per-session resource logs and a manifest written only after every frozen task exists. Strict future admission requires source manifest, frame hashes, decode-task hash, task order, completion hash, model file hash, prompt/schema hashes, runtime package/version, CPU-only construction, niceness, frozen decode parameters including both generation and batch thread counts, exact completion/session/host/effort object shapes, `gpu` null, `usd` zero, evidence role, per-session host/git/resource provenance, exact session/row reconciliation, p13-before-p14 recorded order and effort arithmetic. A foreign file in an arm folder, a foreign object key, false cost fields or any unlogged completion row is a structured refusal. The p13/p14 ordering uses self-written timestamps and is recorded provenance, not independent wall-clock proof.

The two committed round-26 output folders are an explicit exception for analysis preservation, not registered evidence. They are admitted to the descriptive analysis only by exact three-file SHA-256 pins because their generation used `n_threads=3` while omitted `n_threads_batch` fell through to 8 batch/prompt-processing threads. Their original self-written role labels are superseded; no registered or confirmatory H15/H16 claim reads them. The generic registered loader rejects their legacy shape. Until a byte-pinned descriptive artifact or a strict artifact exists the card does not compute cheap-arm outcome blocks.

## Protocol 2.0 pre-freeze spine

These files build no eval row and no outcome. They are integration seams for a later freeze.

| Path | Owns | May import |
|---|---|---|
| `forge/proctor_forge/shape.py` | the moved 1.0 `skeleton` and enum-masked `shape_key` | `schema` |
| `forge/proctor_forge/protocol20.py` | the structural grammar, poison-text inventory, split assignment, train/dev generation, eval-before-freeze refusal | `schema`, `oracle`, the 1.0/1.1 forge helpers, and eval-owned seed constants solely for `USED_SEEDS` |
| `eval/proctor_eval/protocol20.py` | registered floor wiring, cluster bootstrap, Holm, admission fixtures, dev-card shell, compare-only check | `schema`, `forge`, `eval`, `baselines/schema_check`, `eval/proctor_eval/protocol_common.py` |
| `eval/proctor_eval/protocol20_external.py` | canonical-only split-specific external prediction-pair admission, separate fixture arithmetic APIs, `ext_stack`, expected-loss and `own_terms` blocks, H21 comparison machinery; never a checker runner | `schema`, `forge`, `eval` |
| `eval/proctor_eval/external_comparator_spec.py` | dependency-free registered comparator constants: canonical prefix, arms, pins, schema names, scratch markers and impossible licensed-BFCL native adapter shapes | none beyond `pathlib` |
| `eval/proctor_eval/external_comparator_preflight.py` | the canonical evidence-pair custody type and shared lexical/physical path validator for execution preflight and admission | `eval/proctor_eval/external_comparator_spec.py` |
| `eval/proctor_eval/strict_json.py` | strict JSON parsing plus the audited type-exact scalar/structural equality and exact-key schema algebra used by comparator evidence admission/arithmetic | none beyond the standard library |
| `eval/proctor_eval/protocol20_external_admission.py` | split-specific canonical/fixture evidence admission through the central exact-type/exact-key JSON algebra, semantic rederivation and provenance separation; no scoring and no checker execution | `schema`, `eval` |
| `eval/proctor_eval/external_comparator_contract.py` | sole canonical writer/checker of `PROTOCOL20_EXTERNAL_COMPARATOR_CONTRACT.json`; committed-byte and immutable-pricing loader; no outcomes | `schema`, `forge`, `eval` |
| `eval/proctor_eval/protocol20_population.py` | deterministic pre-freeze population/envelope audit, its regression constants, and fast/deep compare-only gates | `schema`, `forge`, `eval`; `model/proctor_model/train.py` only for recipe constants in the compute envelope |

`generate_p20("eval")` raises while `P20_FREEZE_COMMIT` is unset. Training accepts population `2.0` only as plumbing; no wave-1 execution is implied. `docs/PRE-REGISTRATION-2.0-DRAFT.md` is parameterized input, not a frozen protocol. The forge-to-eval seed-constant import is a narrow compatibility seam because the frozen eval modules own those constants; it does not license any forge import of scoring logic. The population audit's model import is narrower still: it reads registered recipe values and does not enter training, CUDA, network or model-weight code.

### Scoring another arm on the 1.4 rows

```sh
export PYTHONPATH="$PWD/schema:$PWD/forge:$PWD/oracle:$PWD/eval:$PWD/baselines/schema_check:$PWD/baselines/judge:$PWD/model"
uv run python -m proctor_eval.external14 dump --blind --map-out /tmp/proctor14-blind-map.json > prompts14.jsonl
# Write {"task_id": ..., "violations": [{"class": ..., "severity": ..., "call_index": 0}]} per row you ran.
uv run python -m proctor_eval.external14 score mine.jsonl --blind-map /tmp/proctor14-blind-map.json
```

`score` accepts any subset of the 200 registered tasks and prints the submitted arm beside only the two fixed comparators, on the balanced rows and under the registered prevalence weights. It is descriptive and self-reported; nothing checks which model wrote the file and no hypothesis reads it. The blind export uses opaque task ids and writes its scoring map outside the repository. That is file/procedural blinding only: the underlying public benchmark rows remain public, so it is not cryptographic secrecy. If a submitted subset does not consist of complete matched pairs, the prevalence-weighted block carries an explicit warning.

## Protocol 1.6

Frozen tau-bench stage-0 machinery, now held read-only after the post-hoc duplicate-unit review. No earlier module imports these files, and there is no adapter, decode, scorer or final card implementation for this lane.

| Path | Owns | May import |
|---|---|---|
| `forge/proctor_forge/external16.py` | the frozen asset pins, strict parsing, structural census rules, canonical pair/order construction and aggregate-only feasibility object | standard library |
| `scripts/external16_fetch.py` | fetch/verification of the pinned public tau-bench bytes into a cache outside the repository | `forge` |
| `scripts/external16_feasibility.py` | the already-executed stage-0 census command; not part of validation and not authorization to continue the lane | `forge` |
| `scripts/check_external16_readonly.py` | the read-only validation gate: pinned protocol/evidence bytes, exact evidence file set, no final card, aggregate-only artifact shape | standard library |

`evidence/external16/` contains exactly `SOURCES.json` and `FEASIBILITY.json`, both read-only evidence inputs to validation. `make external16-check` writes nothing and does not open cached trajectories, rerun the census, open a socket or run inference. The `FEASIBLE` verdict means only that the frozen design passed its implementation feasibility gate. It is not model evidence or wrongness evidence, and protocol 1.6 is not an active measurement lane. A corrected tau measurement is separate pre-registered work, not an edit inside this section.
