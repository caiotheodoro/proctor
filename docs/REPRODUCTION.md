# Reproduction

Offline, from a clean tree:

```sh
make install
make validate
```

`make validate` runs lint, tests, the leak probe, the privacy gate, the placeholder scan, and the path check. It does not read `.env`. It does not open a socket. It does not need a GPU.

Score the model-free arms and check them against the committed card:

```sh
make baselines
```

That writes `artifacts/baselines.json`, `artifacts/flag_everything.json`, and `artifacts/schema_only.json`. It never writes `MEASUREMENT_CARD.json`. On a fresh clone the model-arm artifacts are absent, so it compares every model-free key, `results.post_hoc` included, with the committed card. On a match it prints the count and leaves the card byte-identical. On drift it names each key with the committed and recomputed value and exits non-zero. With no committed card it exits non-zero and points at the writer.

`make card` is the sole writer of `MEASUREMENT_CARD.json`. It writes only from artifacts already on disk. It refuses when a model-free key the artifacts recompute differs from the committed card, and it refuses when rewriting would lose `h4` or `judge` because the artifacts behind that block are absent or fail their completion-file checks. With no card it writes a `NOT_VERIFIED` card naming what is unmet. `make posthoc` rewrites `results.post_hoc` and `verdict_meaning` only, and refuses when a pre-registered model-free key has drifted.

What a clone can regenerate: `flag_everything`, `schema_only`, `h1`, `h2`, `h3`, and `results.post_hoc`. What it cannot: `h4` and `judge`. Their inputs, `artifacts/judge/test.json` and the four `artifacts/train/seed-*/manifest.json` files, are gitignored and were not published. Neither file kept the raw completions. The card's `VERIFIED` records that those artifacts existed when the card was written; a reader cannot check that from the tree. `REPRODUCIBILITY_LEDGER.json` states the same boundary in machine-readable form, with `clone_regenerable` false, the exact missing input paths, and the measurement-card hash; it does not rewrite or repair the historical blocks. A run made with the current harness can be checked: it writes `artifacts/judge/test.completions.jsonl` and `artifacts/train/seed-N/test.completions.jsonl`, and the card code rescores them (`docs/DECISIONS.md`, 2026-12-02).

Judge, when a server is up:

```sh
PROCTOR_JUDGE_BASE_URL=http://127.0.0.1:8000/v1 \
PROCTOR_JUDGE_API_KEY=local \
make judge
```

The model id stays `Qwen/Qwen2.5-1.5B-Instruct` unless `PROCTOR_JUDGE_MODEL` is set. A set override is recorded in the artifact and does not satisfy the pinned-model claim. The server is `cloud/modal_judge.py`; it loads the pinned revision.

Training is `cloud/modal_train.py` on a Modal L4, four seeds, or the same module on an AWS g5 if Modal is down. The command refuses to start on a machine with no CUDA device. Seed 999 is not an argument a caller can pass as a data split; the loader accepts `train` only, and `fit` refuses a row that is not a train row.

```sh
modal run cloud/modal_train.py --mode probe                         # GPU name, memory, installed versions
modal run cloud/modal_train.py --mode train --seed 11 --split dev   # one timed seed; decodes dev, not seed 999
modal run cloud/modal_train.py --mode train                         # four seeds, decodes test
```

Each seed leaves `manifest.json` and `<split>.completions.jsonl` under `artifacts/train/seed-N/` on the calling machine, and those two files, `grpo.completions.jsonl` and the adapter on the `proctor-artifacts` volume. The seeds run one after another, each in its own container. The manifest's `effort` block is the measured cost: seconds per phase, peak memory, GPU name, library versions. Until one exists, the only cost figures are the timeout ceilings in `docs/DECISIONS.md`, 2026-12-02. None of this has been run on a GPU at the pinned versions.

`make replay` is not a separate target. `make baselines` is deterministic from the data seeds and the bootstrap seed, so a second run matches the model-free keys of the committed card's `results` block, and `tests/test_card_regenerates.py` holds that. The three frozen splits are pinned by SHA-256 in `tests/test_forge.py`. `make privacy-gate` is `scripts/privacy_gate.py`: it scans what git lists, and when git lists nothing it walks the tree, so a copy without `.git` is still scanned (`tests/test_gates.py`). The gate matches a fixed list of key shapes and nothing else: OpenAI keys including the project and service-account forms, Anthropic, Stripe, AWS access key ids, Google API keys, Slack tokens, Hugging Face, GitHub, GitLab, Modal token ids and secrets in their fixed `ak-`/`as-` shapes, a `Bearer` header, and a PEM private-key header. `tests/test_gates.py` plants one of each and requires a hit, and holds a list of lookalikes that must not hit. A key in a shape outside that list passes the gate; it is a pattern scan, not an entropy scan.

The interpreter is pinned to 3.12 in `.python-version`. Without the pin `uv sync` takes the newest interpreter on the machine, and on 3.15 that meant building `pydantic-core` from source. `.github/workflows/validate.yml` runs `make validate`, then `make baselines`, then `make validate` again, and fails if the tree changed. A third job, `portable`, repeats `make baselines` and the card, split and golden tests on Python 3.11 and 3.13, on x86-64 Linux, arm64 Linux and arm64 macOS.

The card comparison in `make baselines` is exact equality on figures rounded to six places, with no tolerance. That is stable for a stated reason. Every per-task loss is an integer, because the weights in `CONTRACTS.md` are integers, and `tests/test_card_regenerates.py` checks it on the test split. A sum of integers that small is exact in a double. Each mean and each interval end is one division of such a sum, which IEEE-754 rounds the same way everywhere, and no step calls a library function such as `exp` or `log`. The resampling indices come from `random.Random(seed).randrange`, and the splits from the same generator, pinned by hash. So the unrounded values are the same doubles on any CPython with IEEE-754 doubles, and rounding the same double gives the same figure. What this rests on and does not prove: that CPython keeps the `randrange` stream across versions, which the language reference promises for `random()` only. The `portable` job is the check on that; a drifted key is printed with its committed and recomputed values. A one-unit change in the sixth place is reported as drift, and a test holds that.

`make mutants` copies the tree to a scratch directory, applies 52 one-line mutations to the loss, the bootstrap, the weights, the oracle, the completions check, the trainer, the protocol 1.3 frame and verdict rule and the second readings, and runs the tests against each. A surviving mutant is listed and the target exits non-zero. The list is fixed and hand-written, and the tests were written with it in view, so the count is a regression check on those 52 and not a kill rate for mutants in general. Of m01 to m18, 2 were caught at the revision before `tests/test_golden.py`; `uv run python scripts/mutation_check.py --suite base` repeats that measurement on the current list; it gave 2 of 28 when the list ended at m28, and m29 to m39 were added after that. m19 to m27 are oracle argument rules that the suite let through until `tests/test_golden.py` gained one test per field named in `CONTRACTS.md` section 5 (`docs/DECISIONS.md`, the corrective entry of 2026-12-01). It is not part of `make validate` because it runs the suite 53 times; the CI workflow runs it as a second job. A suite run that exceeds five minutes counts as a kill, so a mutant that hangs cannot hold the job.

## Package release state

The package version in `pyproject.toml` is 0.2.0 while the only historical git tag is `v0.1.0`. `REPRODUCIBILITY_LEDGER.json` records that mismatch in machine-readable form. This repository state is a disclosure, not a release decision: creating a tag, changing the version, signing, or publishing is owner-only.

## Protocol 1.2 model arms

`make validate` rebuilds `STRESS12_CARD.json` from the committed completions and needs no model. To decode an arm again, on a CPU, with no key:

```sh
curl -L -o /tmp/qwen7b.gguf https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/8911e8a47f92bac19d6f5c64a2e2095bd2f7d031/Qwen2.5-7B-Instruct-Q4_K_M.gguf
sha256sum /tmp/qwen7b.gguf   # 65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423
mv evidence/stress12/seed-6143/defs_qwen7b_q4 /tmp/committed-7b
make stress12-decode ARM=defs_qwen7b_q4 GGUF=/tmp/qwen7b.gguf \
    REPO=bartowski/Qwen2.5-7B-Instruct-GGUF REVISION=8911e8a47f92bac19d6f5c64a2e2095bd2f7d031
make stress12
```

The second arm is `ARM=defs_qwen15b_q4`, repository `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, revision `91cad51170dc346986eccefdc2dd33a9da36ead9`, file `qwen2.5-1.5b-instruct-q4_k_m.gguf`, SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`. Both files are Apache-2.0 and ungated. The 7B file is 4.7 GB and needs about 8 GB of memory.

The target installs `llama-cpp-python` 0.3.38 into uv's cache with `uv run --with`; it is not in `uv.lock`, because `make validate` must not need a compiler. The decode is resumable: stop it, run the same command, and it continues after the last completion on disk. It moves the committed folder aside first because a finished folder has nothing left to decode.

What a second decode can and cannot show. Temperature is 0 and the sampler seed is fixed, but llama.cpp's arithmetic depends on the CPU's vector instructions and the thread count, so another host can return different text for some tasks. `make stress12` then writes a different card and `git diff` shows by how much. A byte-identical card is evidence the decode was reproduced; a different one is a measurement of host sensitivity, not a failure of the gate. That comparison has not been run on a second host.

## Protocol 1.3

`make validate` rebuilds `EXTERNAL13_CARD.json` from the committed frame and completions and needs no model and no network. To rebuild the frame from the third-party files, and to decode an arm again:

```sh
make external13-fetch SRC=/tmp/bfcl      # 34 files from two pinned commits, each checked against SOURCES.json
make external13-frame SRC=/tmp/bfcl      # fails unless both splits rebuild byte for byte
make external13-decode ARM=ext_qwen7b_q4 GGUF=/tmp/qwen7b.gguf   # after moving the committed folder aside
```

The model file's address and SHA-256 are printed by `uv run python -m proctor_eval.external13 pin ext_qwen7b_q4`, run with the `PYTHONPATH` the `Makefile` exports. The second arm is `ext_phi4mini_q4`. The registered completions came from a GitHub-hosted runner; the run id is in each `manifest.json` under `run` and in the result entry of `docs/DECISIONS.md`. A decode elsewhere is expected to differ in some strings: the committed second-host folders show by how much on the first 15 questions.

## Protocol 1.4

`make validate` rebuilds `EXTERNAL14_CARD.json` from the committed audit and any finished, pinned completion folders; it needs no model and no network. A folder with fewer than 200 rows is a checkpoint and is ignored by the card. The registered decode is local, exact-prefix resumable, and bounded to 3 inference threads:

```sh
make external14-cases    # regenerate the blinded audit cases; labels are agent-generated evidence
make external14-decode ARM=ext14_qwen14b_q4_p13 GGUF=/tmp/qwen14.gguf
make external14-decode ARM=ext14_qwen14b_q4_p14 GGUF=/tmp/qwen14.gguf
make external14
```

The pinned file is `bartowski/Qwen2.5-14B-Instruct-GGUF` revision `05244aa5d871c661c80082a15d3bce44714d068d`, file `Qwen2.5-14B-Instruct-Q4_K_M.gguf`, SHA-256 `e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008`. `uv run python -m proctor_eval.external14 pin <arm>` prints the address and hash. The decode appends one raw completion at a time and can be rerun after interruption; it refuses a file that is not an exact prefix of the registered task list. The GitHub workflow is a descriptive reproduction only, not the registered VM decode. `make external14-check` fails when the committed card does not regenerate byte for byte. `uv run python -m proctor_eval.external14 dump --blind --map-out /tmp/proctor14-blind-map.json` exports task inputs under opaque ids; the private map stays outside the repository and `score --blind-map /tmp/proctor14-blind-map.json` rescores a self-reported prediction file beside the fixed comparators without calling a model. The blinding is procedural/file-level only.

## Protocol 1.5

`make validate` rebuilds `EXTERNAL15_CARD.json` from the committed off-unit frame and the two byte-pinned completed output folders. Those outputs are preserved only as post-hoc descriptive non-registered evidence: the round-26 harness passed `n_threads=3` but omitted `n_threads_batch`, so batch/prompt processing silently used the recorded host default of 8 threads. Because the one frozen decode is consumed, no replacement run can be registered under protocol 1.5. Blinded audit cases are present, audit labels are absent, and the registered human audit remains unmet. To verify the fresh population from the pinned public bytes:

```sh
make external15-fetch SRC=/tmp/proctor15-src   # 38 files, every byte hash checked
make external15-frame SRC=/tmp/proctor15-src   # strict valid-unit rebuild; the preserved frame fails here
make external15-legacy-unit-audit SRC=/tmp/proctor15-src   # the explicit legacy audit mode
make external15-tasks
make external15-check
```

The strict frame command is not a compatibility gate. After the post-hoc cluster-union correction it must fail against the preserved frame, because that frozen frame is off-unit. The legacy audit mode is the explicit verification path for the preserved bytes: it exits zero only when the frozen evidence hashes are unchanged, `dropped.json` is byte-identical, the corrected rebuild really differs, and every item/trace difference is confined to the audited `cluster_id` reassignment. `evidence/external15/unit_audit.json` records the cheap disclosure counts: 369 frozen frame clusters, 366 corrected frame clusters, the affected item ids and 28 reassigned trace rows. It does not resample tasks and does not report corrected H15/H16 outcomes.

Expected SHA-256 values:

| File | SHA-256 |
|---|---|
| `evidence/external15/eval/items.jsonl` | `f576e4f8e69f3cda2f85bee91a654ec4c4fed4825f3499dc3bf14ac9745ed766` |
| `evidence/external15/eval/traces.jsonl` | `b62127f9477cc943ebdbb53f235e4d26190a2cc39beaa89f728a3683037e0c87` |
| `evidence/external15/eval/dropped.json` | `2bcf8786715d1efddf998bfdf6a866610cd23cf5a58a42e1f18402e465e626ad` |
| `evidence/external15/eval/decode_tasks.jsonl` | `5d54abe381b0f8504853b89fc895df1d066e15dff93bc76375ef6114a6333b23` |

`decode_tasks.jsonl` is the labelless frozen decode input: 536 rows in fixed order, each with exactly `task_id`, `question`, `tools` and `call`. Its task-id order hash is `9dab69404a1f9f75008987aefc7de63f70b5e4a0ed54746758ca344d2d7bb15b`. Checker labels remain in `traces.jsonl`, which the decode harness does not open, and `task_id` is not rendered into the prompt. The identifier string itself still embeds the source item id and generator, so the file is labelless as fields/prompt content but not information-free to the operator or harness. The H15 scoring sample is all 536 tasks in 268 clusters under the defective frozen cluster assignment. The pre-outcome H16 primary subset is the 298 same-item/same-question tasks in 149 clusters under that same off-unit assignment, subset hash `b8505301fe9ddb40f298aae33927e334a7a6b654842723403134973e2abf413e`; heterogeneous pairs remain in H15 and may be reported only descriptively, never as the primary operational checker-status control. No corrected sample or H16 count is reported here, because that would be counterfactual task selection over evidence whose completions cannot be rerun under protocol 1.5.

The pinned model file is `bartowski/Qwen2.5-14B-Instruct-GGUF` revision `05244aa5d871c661c80082a15d3bce44714d068d`, file `Qwen2.5-14B-Instruct-Q4_K_M.gguf`, SHA-256 `e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008`. Do not run `make external15-decode` as protocol-1.5 evidence: the single frozen decode opportunity was consumed by the round-26 mixed-thread outputs, and any replacement requires a new pre-registered protocol or explicit amendment that honestly marks it post hoc. The corrected harness now passes both `n_threads=3` and `n_threads_batch=3`, measures model-load wall/CPU separately, and keeps output outside the repository so the git tree can be clean at inference start and end. Those harness corrections do not retroactively repair the preserved round-26 outputs.

A finished future artifact would be `/tmp/proctor15-evidence/eval/<arm>/` and would be copied into `evidence/external15/eval/<arm>/` only after inference ends. That copy is publication, not part of the clean-tree inference interval. The strict future loader requires one consistent host, one constant git HEAD, clean start/end tree flags, exact runtime and decode bindings including both thread parameters, exact completion/session/effort object shapes, `gpu` null, `usd` zero, exact session/row reconciliation and the recorded p13-before-p14 order. Timestamps are self-written, so the order binding is recorded provenance rather than independent wall-clock proof. The crash rule is fail-closed: completion rows outside closed session records are never deleted, rewritten, estimated or resumed over; they make the checkpoint permanently unadmissible. A graceful interruption that reaches the harness `finally` block closes its session and can be resumed as an exact prefix.

The preserved round-26 generation-loop effort is bounded rather than corrected: p13 records 176778.4 CPU-seconds over 36974.9 measured wall-seconds and p14 records 120663.7 CPU-seconds over 20138.5 measured wall-seconds, but both scopes omit model construction/load and both CPU figures include the unintended batch/prompt-processing threads. The self-written whole-second timestamp spans leave approximately 39.1 seconds for p13 and 9.5 seconds for p14 outside the measured clock scope. No corrected total effort is estimated.

## Protocol 2.0 pre-freeze population audit

`PROTOCOL20_POPULATION_AUDIT.json` is deterministic pre-freeze design evidence. It is not an outcome card, not eval evidence, and not permission to freeze or train on the current population. Its dev money surface is a synthetic-population measurement under the declared cost inputs, not realistic deployment cost evidence.

```sh
make protocol20-population-audit            # sole writer of the audit artifact
make protocol20-population-audit-check      # fast structural check; part of make validate
make protocol20-population-audit-deep-check # explicit full regeneration, compare-only
```

The fast check regenerates the lattice, split, structural-mix, exact token-set-duplication and compute-envelope blocks and compares them with the committed artifact. It also applies the single regression-constant table to the committed deep blocks, but it deliberately does not generate dev rows or recompute the dev money scan; that limitation is the runtime split. The deep target regenerates the complete artifact, including `generate_p20("dev")` and the money surface, and fails unless every byte matches. Neither command generates eval rows, opens a socket, calls a model, measures wall time or chooses a successor population. `train_nearest` is not accelerated in this lane; the audit reports arithmetic comparison counts and leaves the registered floor implementation unchanged.

## Protocol 1.6

`make validate` includes `make external16-check`. That target is intentionally a read-only validation gate, not a regeneration of the census. It reads only committed repository files and verifies:

- the byte hash of frozen `docs/PRE-REGISTRATION-1.6.md`;
- the byte hashes of `evidence/external16/SOURCES.json` and `evidence/external16/FEASIBILITY.json`;
- that `evidence/external16/` contains exactly those two regular files;
- that no `EXTERNAL16_CARD.json` exists;
- that the feasibility artifact is the aggregate-only stage-0 object with verdict `FEASIBLE`, status `null`, the pinned aggregate counts, pins-only source entries, exactly three composite construction digests, and no row-level/outcome-bearing keys.

The gate writes nothing, opens no cached trajectory file, opens no socket, calls no model and runs no inference. CI enforces it because `.github/workflows/validate.yml` runs `make validate`.

The stage-0 verdict means only that the frozen design passed its implementation feasibility gate. It is not model evidence, a discrimination result, a cost endpoint, human-validated wrongness evidence, or validation of the trained detector. After the post-hoc duplicate-unit review, protocol 1.6 is held read-only: the adapter, decode and card commands in the frozen protocol are historical registered interfaces, not authorization to continue this lane. Do not run them as protocol-1.6 evidence. A corrected tau measurement requires a separate pre-registered protocol before outcome use.
