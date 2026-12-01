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

That writes `artifacts/baselines.json`, `artifacts/flag_everything.json`, and `artifacts/schema_only.json`. What it does to `MEASUREMENT_CARD.json` depends on what is on disk:

| State | `make baselines` |
|---|---|
| The card carries `h4` or `judge`, and the artifacts behind them are absent (a fresh clone) | compares every model-free key, `results.post_hoc` included, with the card. Match: prints the count and leaves the card byte-identical. Drift: names each key and exits non-zero |
| The judge artifact and the four manifests are on disk | rewrites the whole card from them |
| No card, or a card with no model-arm block | writes the card; the verdict is `NOT_VERIFIED` and names what is unmet |

`make card` follows the same rule and refuses to write a card that would lose a model-arm block. `make posthoc` rewrites `results.post_hoc` and `verdict_meaning` only, and refuses when a pre-registered model-free key has drifted.

What a clone can regenerate: `flag_everything`, `schema_only`, `h1`, `h2`, `h3`, and `results.post_hoc`. What it cannot: `h4` and `judge`. Their inputs, `artifacts/judge/test.json` and the four `artifacts/train/seed-*/manifest.json` files, are gitignored and were not published. Neither file kept the raw completions. The card's `VERIFIED` records that those artifacts existed when the card was written; a reader cannot check that from the tree.

Judge, when a server is up:

```sh
PROCTOR_JUDGE_BASE_URL=http://127.0.0.1:8000/v1 \
PROCTOR_JUDGE_API_KEY=local \
make judge
```

The model id stays `Qwen/Qwen2.5-1.5B-Instruct` unless `PROCTOR_JUDGE_MODEL` is set. A set override is recorded in the artifact and does not satisfy the pinned-model claim.

Training is `cloud/modal_train.py` on a Modal L4, four seeds, or the same module on an AWS g5 if Modal is down. The command refuses to start on a machine with no CUDA device. Seed 999 is not an argument a caller can pass as a data split; the loader accepts `train` only.

`make replay` is not a separate target. `make baselines` is deterministic from the data seeds and the bootstrap seed, so a second run matches the model-free keys of the committed card's `results` block, and `tests/test_card_regenerates.py` holds that. The three frozen splits are pinned by SHA-256 in `tests/test_forge.py`. `make privacy-gate` is `scripts/privacy_gate.py`: it scans what git lists, and when git lists nothing it walks the tree, so a copy without `.git` is still scanned (`tests/test_gates.py`). The gate matches a fixed list of key shapes and nothing else: OpenAI keys including the project and service-account forms, Anthropic, Stripe, AWS access key ids, Google API keys, Slack tokens, Hugging Face, GitHub, GitLab, a `Bearer` header, and a PEM private-key header. `tests/test_gates.py` plants one of each and requires a hit, and holds a list of lookalikes that must not hit. A key in a shape outside that list passes the gate; it is a pattern scan, not an entropy scan.

The interpreter is pinned to 3.12 in `.python-version`. Without the pin `uv sync` takes the newest interpreter on the machine, and on 3.15 that meant building `pydantic-core` from source. `.github/workflows/validate.yml` runs `make validate`, then `make baselines`, then `make validate` again, and fails if the tree changed. A third job, `portable`, repeats `make baselines` and the card, split and golden tests on Python 3.11 and 3.13, on x86-64 Linux, arm64 Linux and arm64 macOS.

The card comparison in `make baselines` is exact equality on figures rounded to six places, with no tolerance. That is stable for a stated reason. Every per-task loss is an integer, because the weights in `CONTRACTS.md` are integers, and `tests/test_card_regenerates.py` checks it on the test split. A sum of integers that small is exact in a double. Each mean and each interval end is one division of such a sum, which IEEE-754 rounds the same way everywhere, and no step calls a library function such as `exp` or `log`. The resampling indices come from `random.Random(seed).randrange`, and the splits from the same generator, pinned by hash. So the unrounded values are the same doubles on any CPython with IEEE-754 doubles, and rounding the same double gives the same figure. What this rests on and does not prove: that CPython keeps the `randrange` stream across versions, which the language reference promises for `random()` only. The `portable` job is the check on that; a drifted key is printed with its committed and recomputed values. A one-unit change in the sixth place is reported as drift, and a test holds that.

`make mutants` copies the tree to a scratch directory, applies 28 one-line mutations to the loss, the bootstrap, the weights and the oracle, and runs the tests against each. A surviving mutant is listed and the target exits non-zero. The list is fixed and hand-written, and the tests were written with it in view, so the count is a regression check on those 28 and not a kill rate for mutants in general. Of m01 to m18, 2 were caught at the revision before `tests/test_golden.py`; `uv run python scripts/mutation_check.py --suite base` repeats that measurement on the current list and gives 2 of 28. m19 to m27 are oracle argument rules that the suite let through until `tests/test_golden.py` gained one test per field named in `CONTRACTS.md` section 5 (`docs/DECISIONS.md`, the corrective entry of 2026-12-01). It is not part of `make validate` because it runs the suite 29 times; the CI workflow runs it as a second job. A suite run that exceeds five minutes counts as a kill, so a mutant that hangs cannot hold the job.
