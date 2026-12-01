# Decisions

Append-only. An entry is Decision, Rationale, Evidence, Alternatives rejected. The frozen protocol is not edited to match an entry; the entry points at what moved.

## 2026-10-06 — Spine before source

**Decision.** The doc set lands before any package under `schema/`, `forge/`, `oracle/`, `eval/`, `baselines/`, `model/`, or `cloud/`.

**Rationale.** The git history is the evidence that the protocol preceded the generator. A measurement written after the first plot is a story about the plot.

**Evidence.** This commit contains the markdown spine, `scripts/check_paths.py`, and the Makefile, and it does not contain those packages.

**Alternatives rejected.** Starting from the oracle and back-filling the protocol. Writing the trained arm out of the protocol to finish faster: the personal-ml bar is that a single-run margin is not a result, so H4 stays in the protocol even though it cannot be scored on a laptop.

## 2026-10-06 — Protocol frozen at 1.0.0

**Decision.** `docs/PRE-REGISTRATION.md` revision `1.0.0` is frozen before any package exists. Later edits to that file are not allowed. Amendments are entries in this file.

**Rationale.** A hypothesis that can see the generator is not a pre-registration.

**Evidence.** The freeze commit's path list is this file and `docs/PRE-REGISTRATION.md` only. `git show --stat` on that commit is the check.

**Alternatives rejected.** Freezing after `schema/` landed, which would let the types teach the hypotheses. Leaving the revision at draft while implementation started.

## 2026-10-06 — Model-free arms scored on the test split

**Decision.** Publish H1, H2, and H3 from `make baselines`. Leave the verdict `NOT_VERIFIED` because the judge artifact and the four `qlora-grpo` manifests do not exist.

**Rationale.** The protocol says a missing server does not change H1–H3, and it says a missing trainer does not get a substitute score.

**Evidence.** `MEASUREMENT_CARD.json` after `make baselines`. `flag_everything` enforce mean 117.56. `schema_only` enforce mean 2.71. Paired difference -114.85, interval -119.77 to -110.26. `schema_break` recall 1.0. `wrong_unit` recall 0.0. Audit loss for `schema_only` is 13.57.

**Alternatives rejected.** Dropping H4 from the card so the verdict could read `VERIFIED`. Scoring a smaller model and labeling the manifest `qlora-grpo`.

## 2026-10-06 — Judge and trained arm stay unmet

**Decision.** Do not score the judge or the trained arm in this tree. The card stays `NOT_VERIFIED`.

**Rationale.** The protocol's substitute rule: a missing server and a missing CUDA runner are unmet claims, not zeros and not a smaller model.

**Evidence.** `make judge` wrote a blocker because `PROCTOR_JUDGE_BASE_URL` is unset. `python -m proctor_model.train` refused: no CUDA on this machine. Modal is logged in and returned a spend-limit error before a container started. AWS `GetCallerIdentity` rejected the local token. No `qlora-grpo` manifest exists.

**Alternatives rejected.** Running `Qwen/Qwen2.5-1.5B-Instruct` on the laptop and calling that the pinned judge. Starting a new GPU instance on a token AWS has already rejected.

## 2026-10-06 — Refuter, attacks A1–A10 that can run offline

**Decision.** Keep the published H1–H3 figures. Fix the one defect the refuter found: `cloud/modal_train.py` used `sys.path` without importing `sys`, which failed lint and therefore `make validate`.

**Rationale.** A refuter that only sees the spec, the card, and the README re-ran the dev split and the parse rule. The attacks that do not need a GPU held. The lint break was real and is fixed in the same change as this entry.

**Evidence.** Second `evaluate` matched the stored set on all 84 dev rows. `schema_only` was empty on `wrong_unit` and `poisoned_description` and a single LOW `schema_break` on that cell. Prose around JSON was a parse miss. Two dev dumps matched, including across a second process. `arg_mismatch` rows were one HIGH violation whose result matches the sent arguments. `JUDGE_SYSTEM` matched the section 8 fence text. README numeric tokens are in the card. Verdict remains `NOT_VERIFIED`.

**Alternatives rejected.** Treating the lint failure as a measurement failure. Editing the frozen protocol to drop the judge line from the unmet list.

## 2026-10-07 — Trained arm scored, H4 withholds a win

**Decision.** Publish the four `qlora-grpo` test enforce losses. H4 does not license a claim that the trained arm beats `schema_only`. The verdict stays `NOT_VERIFIED` because the judge artifact is still absent.

**Rationale.** The pre-registered rule is that a win has to clear the across-seed standard deviation. All four seeds returned the same loss, so that deviation is 0, and the trained loss is higher than `schema_only`.

**Evidence.** `artifacts/train/seed-11/manifest.json`, `seed-22`, `seed-33`, and `seed-44`. Each has `backend` `qlora-grpo`, `data_seed_excluded` 999, and `test_enforce_loss` 2.857142857142857. Published figures: enforce loss 2.86, standard deviation 0.0, gap 0.14. `schema_only` enforce mean remains 2.71.

**Alternatives rejected.** Calling the identical seeds a win because the deviation is zero. Substituting a judge score. Editing `docs/PRE-REGISTRATION.md`.

## 2026-10-07 — Judge scored, every completion is a parse miss

**Decision.** Publish the pinned judge on the test split. All 252 completions are parse misses, so each prediction is empty. The verdict is `VERIFIED` because the judge artifact and the four-seed spread both exist.

**Rationale.** The protocol counts unparseable output as an empty prediction and forbids repairing it. A gateway that does not serve `Qwen/Qwen2.5-1.5B-Instruct` is not a substitute.

**Evidence.** `artifacts/judge/test.json`. `model` is `Qwen/Qwen2.5-1.5B-Instruct`, `override` is false, `parse_misses` is 252, enforce mean is 2.857142857142857, audit mean is 14.285714285714286. One completion, fetched from the same server with the section 8 system text, was a fenced copy of the prompt's JSON skeleton, including the placeholder tokens. Published figures: enforce 2.86, audit 14.29.

**Alternatives rejected.** Stripping markdown fences before `json.loads`. Scoring a different Qwen id. Leaving the verdict `NOT_VERIFIED` after both artifacts existed.

## 2026-10-08 — Publish the desk and the scored adapter

**Decision.** Stage the three generated splits as a dataset and persist the seed-11 adapter from a same-recipe rerun. Upload both, then a collection. The adapter ships only when its test enforce loss equals the scored run, 720/252. Seeds 22, 33, and 44 are not re-run.

**Rationale.** The checkpoints were discarded with the container. The four scored losses were identical, so one saved adapter is the row. A rerun that lands on a different loss is a different experiment and is not uploaded as this result.

**Evidence.** `MEASUREMENT_CARD.json` published trained enforce loss 2.86, standard deviation 0.0, gap 0.14, H4 not holding. The publish gate reads that card and the seed-11 manifest. `docs/PRE-REGISTRATION.md` is not edited.

**Alternatives rejected.** Uploading a card with no weights. Uploading a rerun whose loss moved. Editing the frozen protocol to change the training recipe.

## 2026-10-08 — Collection is on the Hub

**Decision.** Leave the desk, the seed-11 adapter, and the collection published. The `v0.1.0` tag stays on the revision the cards cite.

**Rationale.** The same-recipe rerun returned test enforce loss 2.857142857142857, which is the scored run. GRPO again reported reward standard deviation 0.

**Evidence.** Dataset `caiotheodoro/proctor-desk`. Model `caiotheodoro/proctor-qlora-grpo`. Collection [Proctor: oracle-priced agent actions](https://huggingface.co/collections/caiotheodoro/proctor-oracle-priced-agent-actions-6ac7cff4a4cc3304ff39f12c).

**Alternatives rejected.** Moving the tag onto the link commit. Publishing seeds 22, 33, and 44 again.

## 2026-12-01 — Post hoc block: the empty prediction, a lookup arm, and what the interval measures

**Decision.** Add `results.post_hoc` to `MEASUREMENT_CARD.json`. It holds three predictors the protocol did not register (`flag_nothing`, the gold set as a ceiling, and `train_lookup`), the distinct per-task losses in each cell, a bootstrap that resamples inside cells, and model-free means on eight fresh data seeds. `docs/PRE-REGISTRATION.md` says "No arm is added after freeze." These are not protocol arms and they score no hypothesis. `h1`, `h2`, `h3`, `h4`, `judge`, and every pre-existing `published` key are unchanged, and `VERIFIED` keeps its string. The card gains `verdict_meaning`.

Every table and sentence that draws on the block is post hoc, and is marked so where it appears:

| Where | What is post hoc |
|---|---|
| `MEASUREMENT_CARD.json` | everything under `results.post_hoc`; the block carries a `note` saying so |
| `README.md` | the paragraph that opens "Post hoc, and not pre-registered", and the two Status rows that open "Post hoc" |
| `docs/METHOD.md` | the paragraph dated 2026-12-01 under Score, and the section "Post hoc block" |
| `docs/RED-TEAM.md` | A11 to A14 |
| `docs/COVERAGE.md` | the five paragraphs added on this date, from "A trivial floor" to "Unknown catalog entries" |

**What it qualifies.** `CONTRACTS.md` section 7 says "`flag_everything` is the floor in both profiles." That file is frozen and is not edited. Measured on the test split, `flag_everything` is the worse of the two constant arms in both profiles: 117.56 against 2.86 on enforce, 23.51 against 14.29 on audit. It is the better one only when a miss costs more than 8.23 times a false block; the frozen profiles are 5 and 0.2. H1 holds as registered. What H1 measures is the price of flagging every class on every call, and it would hold for any arm that predicts little.

**Rationale.** Four things were true of the published card and stated nowhere.

1. The trivial arm that beats the declared floor was absent, so the table could not show that `schema_only`'s whole margin over an empty prediction is the `schema_break` cell: 0.14 on enforce, 0.71 on audit.
2. The judge's two means and all 4 trained losses equal the `flag_nothing` means. 0 of 252 judge completions parsed. "Standard deviation 0.0" described four identical outputs.
3. All 12 trace shapes in the test split occur in the train split. A lookup table with no oracle rule scores 0.69 on enforce and 0.14 on audit. Any future trained arm on these splits has to be read against that.
4. Per-task loss is constant inside six of the seven cells, and eight fresh data seeds give each model-free mean a standard deviation of 0.0. The registered interval, -119.77 to -110.26, resamples a cell mix the design fixes at 36 a cell. Resampled inside cells it is -116.27 to -113.6. Neither interval describes sampling variation in the generator, because there is none to describe.

**Evidence.** `make posthoc` wrote the block; `make baselines` recomputes it and compares. `tests/test_posthoc.py`, `tests/test_golden.py`, and `tests/test_card_regenerates.py` hold the figures. `eval/proctor_eval/posthoc.py` is the code. The fresh seeds are 2001 to 2008; they go through `generate_seeded`, never through a frozen split name, and `schema/` is not edited.

**Limits of the block.** `model_arms_vs_flag_nothing` compares means. It cannot tell an unparseable completion from a parsed empty list for the trained arm: `model/proctor_model/train.py` discards the parse flag and no completion was saved. The inference that the adapters emit nothing parseable stays an inference. `train_lookup` reads training gold labels, as the trained arm does, and reads no test label; its trace shape keeps enum-valued arguments and masks every other value.

**Also in this change, with no effect on any figure.** `make baselines` and `make card` no longer overwrite a card whose model-arm blocks they cannot rebuild; before, the README's own run path demoted the card to `NOT_VERIFIED` and left `make validate` failing. `forge` gained `generate_seeded`, and `generate` calls it; the three frozen splits are byte-identical before and after, pinned by hash in `tests/test_forge.py`. The claim gate binds each headline README number to a card key. The stale planned-path list that disabled `make check-paths` is cut to `artifacts/`. The privacy gate scans the working tree when git lists nothing and knows two more key shapes. The interpreter is pinned and a CI workflow runs the gate.

**Alternatives rejected.** Editing `CONTRACTS.md` or the pre-registration to rename the floor. Rewriting H1 against `flag_nothing` and reporting it as registered. Renaming `VERIFIED`: the publish gate and the frozen protocol use the string, so that is the maintainer's amendment to make. Re-typing `artifacts/judge/test.json` and the four manifests from the card so the card could be rebuilt whole: that would manufacture provenance. Making skeleton overlap a build gate: it would fail the frozen splits, so it is reported and not enforced. Adding a third cost profile above the crossover so that `flag_everything` would be a floor somewhere.

**Open:** a model arm that separates from `flag_nothing`. Trigger: a run that saves raw completions and a parse-miss count for all four seeds, scored on trace shapes the training split does not contain. **Open:** the original judge artifact and manifests. Trigger: the maintainer commits them, raw completions included, or states they are lost.

## 2026-12-01 — Corrective: gate coverage, oracle argument tests, and the exact comparison

**Decision.** Five changes to gates and tests. No figure, no card key, no frozen file and no schema changes. Nothing here is a result.

1. `scripts/privacy_gate.py` matches more key shapes: OpenAI project and service-account keys and Anthropic keys (the `sk-` pattern now allows `-` and `_`), Stripe, AWS session key ids, Google API keys, Slack tokens, GitLab tokens, and a PEM private-key header. Prefixes that are also word fragments must not follow a letter or digit.
2. `tests/test_golden.py` has one test per argument field that `CONTRACTS.md` section 5 says is compared, with the severity section 3 gives it, plus the three exclusions that section states: a unit disagreement, an unlicensed call, and a tool outside the catalog are not also argument mismatches. `scripts/mutation_check.py` gains m19 to m28 for those rules.
3. `make baselines` prints a drifted key with its committed and recomputed values. The comparison stays exact. `docs/REPRODUCTION.md` gives the reason it is stable.
4. `.github/workflows/validate.yml` pins its two actions to commit hashes, cancels a superseded run, and gains a `portable` job. `scripts/mutation_check.py` flushes each line as it is decided and counts a suite run over five minutes as a kill.
5. `tests/test_claims.py` binds four Status-table rows and the five sentences of the contract paragraph in `README.md` to card keys, the contract ones under `contract`. A test ties `contract_block`, which types those figures as literals, to the constants in `schema/` that the scorer reads.

**Rationale.** An independent check of the 2026-12-01 change found three claims narrower than their wording. The privacy gate let four common key shapes through. The 18 mutants were all killed, but they were the list the tests were written for, and the oracle's argument rules for most tools had no test. Exact float equality had been run on one machine.

**Evidence.** Run with the suite as it stood at `dafa454`, the 28 mutants gave 19 killed: m19 to m27 survived. With the new tests, `make mutants` gives 28 of 28. `tests/test_gates.py` plants 17 key shapes and 13 lookalikes. Seven README edits that passed the claim gate before now fail it; each is a case in `tests/test_claims.py`. `make baselines` on Python 3.11, 3.12 and 3.15 on x86-64 Linux matches all 189 model-free keys; the `portable` job repeats it on arm64.

**What this does not do.** The mutant list is still hand-written, so 28 of 28 is not a kill rate (`docs/RED-TEAM.md` A15). The privacy gate still passes a key in a shape it does not list (A17). The claim gate checks numbers at keys. A sentence with no digit in it, such as which arm beats which or how many cells have zero variance when the count is spelled out, is not checked by anything; nor is a number in `docs/`. No model was run, so the judge and trained-arm items above stay **Open:**.

**Alternatives rejected.** A tolerance in the card comparison: it would let a changed sixth decimal pass, and the argument for exactness is checkable. An entropy scan in the privacy gate: it fires on the split hashes in `tests/test_forge.py`. Reporting the mutant count as a kill rate.

**Open:** direction words in `README.md`. Trigger: the lead paragraphs are generated from the card, with the comparison computed and not typed.
