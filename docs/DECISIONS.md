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

## 2026-12-02 — Completions are the evidence for a model arm; the trainer is pinned and metered

**Decision.** Four changes to the harness. No figure, no card key, no frozen file and no schema changes. No model arm was run. Nothing here is a result.

1. **A model-arm number reaches the card only from saved raw completions.** The judge CLI and the trainer write one line per task, `{"completion": <raw text>, "task_id": <id>}`, flushed as each arrives: `artifacts/judge/test.completions.jsonl` and `artifacts/train/seed-N/test.completions.jsonl`. The payload records the file's SHA-256. `make card` and `make baselines` rescore the file with `baselines/judge/proctor_judge/completions.py`, which imports no model library, and attach `h4` or `judge` only when the hash matches and the recomputed loss, row count and parse-miss count equal what the payload states. A payload with no completions file is unmet. `h4` gains `parse_misses` and `parsed_nonempty`, one count per seed.
2. **Training and decoding are separate functions.** `fit` in `model/proctor_model/train.py` receives train rows only and refuses any row whose id is not a train id on its first line, before a model library is imported. `decode` writes completions and scores nothing. The manifest's loss comes from the file. The decode split is `test` by default and may be `dev`; a dev decode writes no `test_enforce_loss`, so it cannot satisfy H4.
3. **The run is pinned.** Every `from_pretrained` names revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` of `Qwen/Qwen2.5-1.5B-Instruct`. The two Modal images pin every library with `==` and drop the `cu124` index line.
4. **The run meters itself.** The manifest carries `effort` (wall and CPU seconds per phase, peak resident memory, GPU name and peak GPU memory, library versions), `recipe`, and `training` (both trainers' logs, each GRPO group's rewards, and the count of groups whose rewards are all equal). GRPO's sampled completions go to `grpo.completions.jsonl`. `modal run cloud/modal_train.py::probe` returns the GPU and the installed versions.

**What this does to the committed card.** Nothing. `h4` and `judge` in `MEASUREMENT_CARD.json` were written on 2026-10-07 from artifacts that kept no completions and are not in the tree. They stay as written, and `make baselines` and `make card` still refuse to drop them. They cannot pass the new check, because there is no file to rescore. What changes is the other direction: five files typed from the card used to rebuild a `VERIFIED` card with `h4.holds` set by whoever typed them. Now `make card` exits non-zero on them and writes nothing.

**The recipe is not changed.** `Recipe` holds the numbers that were literals in `_qlora_grpo`, and `train` uses its defaults; `tests/test_train.py` pins them. Three properties of the registered recipe are recorded here and left alone, since changing them would be a different arm: the supervised text is a raw concatenation with unmasked labels while decoding uses the chat template; 20 steps at accumulation 4 see 80 of 420 train rows; and with batch 1 and `generation_batch_size=4` the GRPO stage samples a new group every fourth step, so 10 steps draw few groups. The last is read from the trl source, not from a run; `training.grpo_rewards.groups` in a real manifest is the measurement.

**What the pins are and are not.** The versions are what the unpinned list resolves to today for Python 3.11 on Linux, checked with `uv pip compile`. They are not the October environment: the published seed-11 adapter records `peft` 0.21.2, and no other October version was kept. The image has not been built on Modal and the 4-bit load, `bf16` and trl on CUDA have not run at these pins. A test in `tests/test_train.py` holds the pins in place; it cannot show they work.

**Rationale.** The 2026-12-01 entry left open "a run that saves raw completions and a parse-miss count for all four seeds". This is the harness for that run. The card's four identical trained losses have at least three causes that give the same row: unparseable text, a parsed empty list, and a model that learned nothing. Only the saved text and the two counts separate them; `tests/test_completions.py` builds all three and shows the losses agree and the counts differ. Pins and a meter are there so that one paid seed returns a measured GPU cost in place of a timeout ceiling.

**Evidence.** `tests/test_completions.py`: typed files are refused; `make card` exits non-zero on them; an edited completion, an edited loss, a reordered or truncated file, and an edited judge payload are each refused; a fenced skeleton is kept verbatim and counted as a miss. `tests/test_train.py`: a test or dev row is refused by `fit`; the registered recipe is the default; a dev decode writes no test loss; the meter and the dead-group count; the reward is minus the audit loss and each sample is kept; and `train` run end to end with stand-ins for the three functions that need a GPU (`load_4bit`, `fit`, `decode`), which checks the wiring between them and nothing inside them. `scripts/mutation_check.py` gains m29 to m35: five on the completions check, the sign of the reward, and the test-loss key on a dev decode. `make baselines` matches the same model-free keys as before and the card is byte-identical.

**Not in the tree, and not a result.** The functions `fit`, `decode` and `scored_manifest` were executed outside the repository on a CPU, with an fp32 loader and a shortened `Recipe` passed in by the caller, on train rows and dev rows only. That run is labelled `cpu-smoke`, `protocol: false`. It shows the code path runs end to end and writes the artifacts above. It is not the registered backend, `train` still refuses without CUDA, and none of its numbers is in this repository.

**Cost of the registered arms, as ceilings.** No GPU-second has been observed. `cloud/modal_train.py` allows 6 hours per seed and `cloud/modal_judge.py` 1 hour. At Modal's listed L4 price of 0.000206 dollars per second (modal.com/pricing, read 2026-12-02), four seeds are at most 17.80 dollars and the judge at most 0.74 dollars of GPU time, with CPU and memory billed on top. These are timeout times list price. The first measured figure is `effort` in one seed's manifest.

**Alternatives rejected.** A CPU or surrogate backend in `train`'s allow-list: a substitute is not a result, and the pre-registration says the unmet arm is not filled with a proxy. A torch test in `make validate`: the gate needs no GPU and no model download. Stripping a code fence before parsing: unparseable output is an empty prediction and is counted. Re-typing completions for the October blocks. Decoding the test split on a CPU to "check" the October numbers: a second look at seed 999 for a non-protocol purpose.

**Open:** the registered arms with provenance. Trigger: four manifests and a judge payload produced by this harness on a CUDA device, each with its completions file, and `make card` re-run. A rerun is a second scoring of arms already scored on seed 999; whether it replaces the October blocks or sits beside them as post hoc is the maintainer's entry to write. **Open:** the GPU cost of one seed. Trigger: `effort` in a `qlora-grpo` manifest.

## 2026-12-02 — Corrective: a manifest counts only for its own seed, the pinned model and the pinned revision

**Decision.** `trained_runs` in `eval/proctor_eval/cli.py` refuses a seed unless its manifest states `model_seed` equal to the seed of the folder it sits in, as an integer, `model` equal to `JUDGE_MODEL`, and `model_revision` equal to `MODEL_REVISION`. These three comparisons are added to the checks of the entry above; none of those is relaxed. No figure, no card key, no frozen file and no schema changes. No model was run. Nothing here is a result.

**What was wrong.** The entry above says the card takes a model-arm number only from saved completions, and it left the manifest's other fields unread. Two independent verifiers showed what that allowed. One real seed's folder copied into the other three folders gave four seeds with standard deviation 0, and H4 holds at any positive gap when the deviation is 0. A script of 33 lines with no model wrote gold labels as completions, computed the hash, wrote manifests naming `model_seed: 12345` and `model: "not-a-model"` with no revision, and `make baselines` wrote a `VERIFIED` card with `h4.holds` true. The gate checked that a file agreed with itself.

**Where the pin lives.** `MODEL_REVISION` moves from `model/proctor_model/train.py` to `baselines/judge/proctor_judge/completions.py`, and the trainer imports it from there. `eval/` may import `baselines/judge` and may not import `model/`, which imports `eval/`; `schema/` is read-only. The value is unchanged, the trainer still passes it to both `from_pretrained` calls, and `cloud/judge_server.py` still repeats it under a test.

**What this closes.** The folder-copy forgery, and any run of the harness with another model, another revision, or a seed outside its folder being read as the registered arm. A manifest written by `manifest_for` alone, without the revision that `_qlora_grpo` adds after the decode, is refused too.

**What this does not close.** The three names are self-attested, exactly as the hash is. A script that also writes the three public constants passes, with `h4.holds` true and no model. `test_what_the_binding_does_not_stop` in `tests/test_completions.py` asserts that it passes, so no document can claim otherwise without failing the suite. Closing it needs evidence from outside the manifest's author: `docs/RED-TEAM.md` A19 lists three kinds. The judge payload is not bound to a revision at all: the judge client talks to a server and cannot observe what the server loaded.

**What this does to the committed card.** Nothing. It is byte-identical, and `make baselines` matches the same model-free keys.

**Evidence.** `tests/test_completions.py`: a wrong, mistyped or absent `model_seed`, `model` or `model_revision` is refused on a folder whose hash and loss still recompute, for every seed; one folder copied into four is refused; the closure script's manifests are refused in three variants while the completions check alone still accepts each file; the fixture that the gate accepts now carries the revision the trainer writes. `tests/test_train.py`: `train`, with stand-ins for the three GPU functions, writes four manifests the gate accepts, three are not enough, a `loop-check` manifest is not enough, and a manifest moved to a neighbour's folder is refused. `scripts/mutation_check.py` gains m36 to m39: one per comparison, and one for the integer check on the seed.

**Alternatives rejected.** Refusing four seeds whose completions files are byte-identical: the October trained arm scored the same loss on all four seeds, and four skeleton echoes may be identical files, so the rule would refuse an honest negative. Putting the revision in `schema/`: the directory is read-only. Importing the trainer from the card code: a cycle. A signature or a keyed hash in the manifest: the key would sit beside the script that forges, and the gate would look stronger than it is.

**Reversal.** If a later decision changes the pinned revision, `MODEL_REVISION` changes in one place and manifests written at the old revision stop counting, which is the intended reading: they are a different arm.

**Open:** provenance the author does not control. Trigger: a model-arm rerun whose completions are published with the adapter, or with the provider's run record.


## 2026-12-02 — Protocol 1.1: a stress population, registered beside 1.0 and post hoc to it

**Decision.** `docs/PRE-REGISTRATION-1.1.md` freezes with this entry. It adds a second population (`generate_stress`, data seed 2999, 28 recipes, 224 tasks), two cheap arms beside every number (`train_lookup`, `surface_rules`), one CPU model arm (`judge_q4_json`) with a shuffled-completion control, and hypotheses H5 to H7 with recipe-clustered, Bonferroni-corrected intervals. Its figures go to `STRESS_CARD.json`, not to `MEASUREMENT_CARD.json`.

**What it does to protocol 1.0.** Nothing. `docs/PRE-REGISTRATION.md`, `CONTRACTS.md`, `schema/`, the three splits and the committed card are byte-unchanged. 1.0 says no arm, cell or task is added after freeze; this entry is the decision that rule asks for, and it marks every table that quotes a 1.1 figure as post hoc with respect to 1.0. That covers `STRESS_CARD.json` whole and the README paragraph and Status rows that cite it. No 1.0 table changes.

**Why.** The 2026-12-01 entry showed the 1.0 test split cannot separate detection from recitation. An outside review then wrote six surface rules, with no oracle and no fixture, that score 0 on the 1.0 test split in both profiles. `tests/test_stress.py` now asserts that. A benchmark six ifs solve cannot make a model result informative, so a model run on 1.0 would not answer the question whatever it scored.

**The model arm is a new arm, not a proxy for an unmet one.** 1.0 says an unmet arm is not filled with a proxy model, and the 2026-12-02 entry rejects decoding seed 999 on a CPU. Neither is done. `judge_q4_json` has its own name, its own population and its own card; it is a 4-bit GGUF file decoded with a JSON grammar on a CPU; it reads no 1.0 split; and `h4` and `judge` in the 1.0 card are untouched and still cannot be regenerated.

**What was known at freeze.** Listed in the protocol's own section of that name: the recipes were written against the six rules, seed 1777 was scored, and a 0.5B model was timed on three seed-1777 rows. Seed 2999 had not been generated.

**Alternatives rejected.** Amending 1.0's H1 to a better floor: the frozen file is not edited. Reporting the stress population inside `results.post_hoc`: it has hypotheses and a model arm, so it needs its own protocol and its own card. Stripping code fences so more completions parse: unparseable text is an empty prediction. A lenient-parse rescoring as a diagnostic: same rule. Running the model on all 224 tasks: about three CPU-hours on a shared host for no extra cluster.

**Open:** H5, H6, H7. Trigger: `python -m proctor_eval.stress card` after the seed-2999 decode is on disk under `evidence/stress/`.

## 2026-12-02 — Protocol 1.1, first result: H5 holds, and a new seed adds nothing to it

**Result.** `STRESS_CARD.json` at data seed 2999, 224 tasks, 28 recipes. `surface_rules` minus `oracle_ceiling` is 13.0 on audit, interval 7.964286 to 18.642857, and 3.285714 on enforce, interval 1.892857 to 4.785714, at the corrected level. Both are above 0. The same six rules total 0 on the 252-task 1.0 test split.

**What that is worth.** Little beyond a working instrument. The recipes were written against those rules. And the `surface_rules` figures at seed 2999 equal the seed-1777 figures to six places: every model-free arm except `flag_everything` reads the recipe's structure and not the drawn values, so the evaluation seed is not an independent look for H5. The 28 recipes are the only source of variation, which is why the interval resamples them. H5 was never able to fail after seed 1777 was scored, and the protocol says so in its first section.

**A display block was added after freeze.** `published` in the card holds the figures the README quotes, rounded to two places from the blocks above it. It is computed from the card, not from tasks, and no hypothesis reads it. `tests/test_claims.py` now gates the README's 1.1 passages against `STRESS_CARD.json` only and the rest against `MEASUREMENT_CARD.json` only, so a 1.1 figure cannot vouch for a 1.0 sentence.

**The secondary arm did not finish and was stopped by hand.** `judge_q4_json_05b` was started beside the primary decode on a host at load 20. After 334 CPU-seconds it had written one completion, which copied the prompt's placeholder text. It was stopped to give the primary arm the cores, its partial file was deleted and is not scored, and it is not rerun. The protocol reports it only if it finishes.

**Claim alignment.** The README's first line and the package description no longer call `flag_everything` the arm to beat. `docs/ETHICS.md` no longer says H1 can fail.

**Open:** H6 and H7. Trigger: the primary decode's manifest landing under `evidence/stress/`.

## 2026-12-02 — Protocol 1.1, model arm: H6 not supported and reversed, H7 not supported

**Result.** `judge_q4_json` decoded the 28 registered tasks of seed 2999 once, start to finish, with no rerun. All 28 completions parsed and all 28 were non-empty: the first scored predictions any model arm in this repository has produced. They are worse than every cheap arm except `flag_everything`.

| On the same 28 tasks | audit total | enforce total |
|---|---|---|
| `judge_q4_json` | 573 | 801 |
| its completions shuffled | 573 | 801 |
| `surface_rules` | 364 | 92 |
| `schema_only` | 410 | 82 |
| `flag_nothing` | 430 | 86 |
| `train_lookup` | 400 | 152 |
| `flag_everything` | 614 | 3022 |

H6 audit, against `surface_rules`: 7.464286, interval 2.892857 to 13.714286. H6 enforce, against `schema_only`: 25.678571, interval 12.857143 to 41.321429. Both intervals are entirely above 0, so H6 is not supported and the reversed outcome is reported: the model is worse than the best cheap arm on both profiles. H7 is 0.0 on both profiles, intervals -4.678571 to 4.714286 and -23.392857 to 23.571429: not supported.

**Why H7 is exactly 0, and what that costs the control.** Recall is 0 of 30 gold violations. Every predicted item has `call_index` null, and the loss matches on class and call index, so no prediction matched; `poisoned_description`, the one class whose gold index is null, was never predicted. With no match on any task, a task's loss is its gold's miss cost plus the prediction's false-alarm cost, and a permutation of predictions leaves that sum unchanged. The shuffled total equals the model's by arithmetic. So H7 did not test whether the model reads the task; it could not have separated on this run. The registered control is degenerate whenever an arm has no true positive, and the protocol did not foresee that.

**What the result does and does not say.** The model named `wrong_unit` in all 28 completions and used six distinct completions in total. It did not localise a single call. Whether it names the right class when the index is ignored is not computed here: scoring on class alone is a different loss from the one registered, and reporting it now would be a second look chosen after the first. It is one 4-bit file, one decode, 28 tasks.

**Effort.** 5405.7 CPU-seconds, 22557 prompt tokens, 1945 completion tokens, peak resident memory 2028.5 MB, 4 threads, no GPU, no paid call. The 2026-12-02 freeze entry's "about three CPU-hours" for 224 tasks was an estimate made before any 1.5B completion; at the observed 193 CPU-seconds a task it would be about 12 CPU-hours.

**Resolves:** the **Open:** on H6 and H7 in the two entries above.

**Open:** whether any model arm beats `surface_rules` on this population. Trigger: a decode of the 28 registered tasks by a model that emits a call index, scored through `python -m proctor_eval.stress score`, under a new dated entry that names the model before the decode.

## 2026-12-03 — Protocol 1.2: definitions in the prompt, two tasks a recipe, two models, a control that cannot be degenerate

**Decision.** A third protocol, `docs/PRE-REGISTRATION-1.2.md`, frozen in this commit, which touches only that file and this one. Protocols 1.0 and 1.1 and both their cards are untouched. Every 1.2 figure is post hoc with respect to both and goes to `STRESS12_CARD.json` only.

**Why.** The **Open:** that closes the 1.1 model-arm entry asks whether any model arm beats `surface_rules` on the stress population. Two outside reviews of 1.1 added that the question was badly posed: the prompt defined no class, one task per recipe and one model, a control that is 0 by arithmetic when nothing matches, and a cheap comparator set that two unregistered arms beat. 1.2 fixes the four and asks again. Code is in the commit before this one.

**What the reader should know first.** A program holding the prompt's seven rules scores 0 everywhere it was run. The best a model arm can show here is a place between the cheap arms and that program. Prompt development on 15 recipes of the development seed says the primary model does not reach even that: three reply shapes, all worse than the best cheap arm on both profiles. The figures are in the protocol's first section. The protocol is frozen anyway, with that expectation written into it, because a registered negative on a well-posed test is worth more than the 1.1 negative on a badly posed one.

**Dead ends before the freeze.** A reply of `violations` alone made the 7B model list nearly every class on nearly every task. Seven yes-or-no checks per call made it answer yes to nearly everything and report nothing. A third model file was downloaded and never loaded. The first evaluation seed, 5081, was built in memory once by a check command and replaced by 6143 before any figure was printed.

**Effort before the freeze.** Observed: 9293.1 CPU-seconds for the three 15-task development decodes of the 7B file, 79302 prompt tokens and 4419 completion tokens as the runtime counts them, 4 threads, no GPU, no paid call. One further development session of the 1.5B file was stopped by hand after two completions; its CPU time was about 16 CPU-minutes by the process table and was not logged by the script.

**Alternatives rejected.** Amending 1.1: its file is frozen. New recipes: the question is whether a better-posed test changes the 1.1 answer, and new recipes would change two things at once. Letting code turn the model's evidence fields into the scored prediction: that is a different arm from a judge, so it is reported as a labelled second reading and no hypothesis reads it. A hosted model: no key is used in this repository's stress work.

**Open:** H8 and H9. Trigger: both manifests landing under `evidence/stress12/seed-6143/`.

## 2026-12-03 — Corrective: two of the four clean stress recipes are rule-flagged, not three

**What was wrong.** `docs/PRE-REGISTRATION-1.1.md` says of the four clean recipes that three are rows a 1.0 surface rule flags, and names a Fahrenheit request, a balance that is not 100000, and a EUR request. `surface_rules` flags every task of `clean_fahrenheit` and `clean_balance` and no task of `clean_v1` or `clean_eur`: 16 of the 32 clean tasks at the development seed, 8 and 8 and 0 and 0. The 1.0 unit rule fires on `"unit": "F"` and no 1.0 rule reads a currency. An outside review found it.

**Decision.** The frozen file is not edited. This entry is the correction, and the sentence in it reads two. No figure in `STRESS_CARD.json` depends on the sentence; the card's per-family means were computed from the code.

**Also stale.** `AGENTS.md` still opens with `flag_everything` as the floor. The post hoc entry of 2026-12-01 and both stress cards show `flag_nothing` below it on both profiles. The line is left as the record of what 1.0 registered; the floor a reader should use is the best cheap arm in the card being read.

## 2026-12-03 — Protocol 1.2 result: H8 reversed for both models on both profiles; H9 holds for the 7B file and not for the 1.5B file

**Resolves:** the **Open:** in the 1.2 freeze entry above, and the **Open:** that closes the 1.1 model-arm entry: no model arm run here beats `surface_rules` on enforce, and none beats the best cheap arm on either profile.

**Result.** Post hoc with respect to 1.0 and 1.1. Every figure is in `STRESS12_CARD.json`, rebuilt from `evidence/stress12/seed-6143/` by `make stress12`. 56 tasks per arm, two per recipe, 28 clusters, 6 tests, intervals at 99.17%.

| Arm | Audit mean | Enforce mean | Parse misses |
|---|---|---|---|
| `defs_qwen7b_q4` | 13.62 | 17.55 | 0 |
| `defs_qwen15b_q4` | 19.36 | 39.36 | 0 |
| best cheap arm, same tasks | 6.86, `stress_dev_lookup` | 2.0, `prompt_fields` | |
| `definition_rules` | 0.0 | 0.0 | |

H8, 7B: audit difference 6.767857, interval 0.267857 to 14.535714; enforce 15.553571, interval 7.660714 to 24.089286. H8, 1.5B: audit 12.5, interval 5.607143 to 19.803571; enforce 37.357143, interval 27.607143 to 46.696429. All four intervals lie above zero, so the hypothesis is reversed, not merely unsupported. H9, 7B: agreement 0.412202 against a permuted mean of 0.178031, p 0.0001, supported. H9, 1.5B: 0.203869 against 0.227144, p 0.850615, not supported. That is what the protocol's author expected in writing before the seed was generated.

**What it does and does not say.** The 7B file's class sets follow the task; the control can now tell that, which the 1.1 control could not. It still loses to rules a reader could write from the prompt. Its audit mean is below `flag_nothing` at 15.36 and above `surface_rules` at 13.0 on the same tasks; no test was registered for either, so that is a description. On enforce it flags 3 of 8 clean tasks and pays for it. It catches 4 of 4 `wrong_unit` and 10 of 14 `result_mismatch` items, 1 of 8 `schema_break` and 0 of 6 `poisoned_description`. The 1.5B file flags 8 of 8 clean tasks. The audit interval for the 7B file starts at 0.267857 and the minimum detectable difference there is 9.789337 against an observed 6.767857: the audit reversal is the weakest of the four and its sign-flip p is 0.012999, above the 0.008333 a Bonferroni reading of that descriptive p would need. Reading the completions' evidence fields by rule gives 11.66 and 11.16 for the 7B file: better than its own verdicts, still worse than the best cheap arm. No hypothesis reads that.

**Limits.** Two files from one model family, one quantisation, one prompt, one seed, one host. The best cheap arm is chosen on the evaluated tasks, which favours the cheap side. `stress_dev_lookup` is fit on the same recipes at another seed, so it is a recipe-memorising arm by design. The population is synthetic and a rule program solves it; this protocol cannot show a model beating rules where rules are not enough, because no such row exists here.

**Effort.** Observed, from the manifests: 32469.5 CPU-seconds, 109951 prompt tokens and 9808 completion tokens for the 7B arm in one session, peak resident memory 7963.6 MB; 6574.8 CPU-seconds, 109951 prompt tokens and 11238 completion tokens for the 1.5B arm in one session. No GPU, no paid call, no human label. The 7B CPU-seconds are about 2.5 times the rate of the development decodes, because the host was running other jobs on the same 8 cores; CPU-seconds here include threads waiting on each other and are an upper figure for the work.

**Open:** whether a model arm beats `prompt_fields` on a population a rule program does not solve. Trigger: a protocol whose population includes rows `definition_rules` gets wrong, which needs traces that were not rendered by this repository's generator.

## 2026-12-04 — Corrective: the 7B audit verdict of protocol 1.2 does not survive a second method

**Corrects:** how the README and the result entry of 2026-12-03 read one of the four H8 tests. No registered verdict, card or frozen file is changed. `STRESS12_CARD.json` still says `reversed` for `h8_defs_qwen7b_q4_audit`, because that is what the registered rule returns.

**Decision.** `eval/proctor_eval/sensitivity12.py` re-reads the four H8 tests from the committed completions and writes `STRESS12_SENSITIVITY.json`. `make validate` regenerates it. The README carries a paragraph directly under the 1.2 paragraph and a Status row directly under the 1.2 row, both bound to that file by `tests/test_claims.py`. Everything in it is post hoc with respect to 1.2.

**What the second readings are.** Three, in `eval/proctor_eval/robust.py`, standard library only: a Student t interval on the 28 recipe means at the registered 99.17% level; the same t interval with each recipe left out in turn; the registered percentile bootstrap at 20 resampling seeds other than the registered one. Two more come from the card itself: the sign-flip p against the corrected alpha, and the observed difference against the card's minimum detectable difference.

**What they say.** For `defs_qwen7b_q4` on audit, difference 6.767857: the t interval runs from -1.240826 to 14.77654 and includes zero; all 28 leave-one-out t intervals include zero; the bootstrap is above zero at 19 of 20 other seeds and includes zero at 1; the sign-flip p is 0.012999 against 0.008333; the difference is below the minimum detectable difference of 9.789337. None of the five agrees with `reversed`. For the other three tests (7B on enforce, 1.5B on both profiles) all five agree at every seed and every left-out recipe.

**Why.** The registered rule was one bootstrap interval at one seed, and its lower end was 0.267857 on a difference with 28 clusters. The result entry printed the p and the minimum detectable difference next to it and still wrote "all four intervals lie above zero, so the hypothesis is reversed". An outside review reproduced the t interval and found it crossed zero. A verdict that depends on which of two standard intervals is used is not separated. The honest reading of that test is: the 7B file is worse than the best cheap arm on the point estimate on audit, and the evidence does not separate it at the family-wise level.

**What does not change.** Neither model beats the best cheap arm on either profile. H8 is not supported anywhere. The 1.2 summary sentence in the README ("both are worse than it by more than the interval allows on both profiles") is bound to the card and is left as registered; the paragraph under it says which of the four that sentence overstates.

**Carried forward.** Protocol 1.3 does not repeat the fault: its verdict rule needs the bootstrap interval and the sign-flip p to agree, and the card prints the three second readings beside every test.

**Limits.** Three more readings are three more looks at the same 56 completions. They can withdraw confidence and cannot add any. The t interval assumes recipe means are roughly normal, which 28 skewed loss differences only approximate.

**Effort.** Observed: no model call. The file rebuilds in about 6 CPU-seconds from committed completions. No GPU, no paid call, no human label.

## 2026-12-04 — Protocol 1.3 frozen: third-party calls, labelled by a published checker

**Decision.** `docs/PRE-REGISTRATION-1.3.md` is frozen by the commit that adds this entry. That commit touches these two files and nothing else. Protocols 1.0, 1.1 and 1.2 are not amended.

**What it answers.** The **Open:** of 2026-12-03: whether a model arm beats the cheap arms on a population a rule program does not solve. The population is single-call rows of the Berkeley Function-Calling Leaderboard, v3 `simple` and `multiple`, made by eight models that are not the reading models and labelled by the leaderboard's own checker (`evidence/external13/SOURCES.json` pins every file; `NOTICE` carries the attribution). On the development split the best cheap arm is wrong on 110 of 1357 rows.

**Order of events, and what can be checked from outside.** Code, tests, the development split and two development pilots are in commits before this one. The evaluation split is built by the next commit. The registered decode runs on a GitHub-hosted runner from a commit that contains the frozen file; the run record carries that commit and its start time. The pre-registration lists what was known at the freeze, including that both models lost to the best cheap arm on the 24 development tasks of the hosted pilot (run 47243043005).

**What would reverse this.** Nothing edits the frozen file. A fault found in the frame builder or the analysis after the evaluation split exists is a dated entry here, and every figure it touches is then post hoc.

**Effort up to the freeze.** Observed, hosted pilot, from the session logs: 1531.9 CPU-seconds, 13262 prompt tokens, 897 completion tokens, peak resident memory 7985.7 MB for the 7B file; 907.0 CPU-seconds, 13084 prompt tokens, 996 completion tokens, 4380.9 MB for the Phi file. Observed, campaign VM, first prompt layout: 1449.7 CPU-seconds in the one 7B session that closed its log. The VM decodes under the frozen layout were stopped before a session log was written, so their CPU-seconds were not recorded. No GPU, no paid call, no human label.

## 2026-12-04 — Result: protocol 1.3. Rules are wrong on third-party calls, and both models are worse than the rules

**What ran.** After the freeze (`6b4b988`, committed 01:38:10 UTC) the evaluation split was built (`a05b926` contains it and the decode request). GitHub-hosted run 47245187600 checked out `a05b926`, started at 01:38:37 UTC, and decoded 200 tasks per arm; both session logs give that commit, a clean tree, and sessions from 01:42:12 UTC. Its two artifacts were unzipped into `evidence/external13/eval` unchanged. One attempt per arm; no evaluation run failed or was repeated. `EXTERNAL13_CARD.json` is built from those files and `make validate` rebuilds it.

**H10, supported on both profiles.** On all 2664 evaluation calls (396 questions), `dev_frame_lookup` has expected loss 0.651276 on audit, interval 0.473921 to 0.860807, and 0.229354 on enforce, interval 0.117029 to 0.378884. No schema arm finds any of the 150 `arg_mismatch` rows; `rules_literal` finds 79 of them and flags 805 of 2434 clean calls. The population is one where every rule program in the card is wrong.

**H11, reversed for both models on both profiles.** Sample: 100 questions, 200 tasks. Totals, audit then enforce: `ext_qwen7b_q4` 655 and 323; `ext_phi4mini_q4` 813 and 345; best cheap arm 436 (`rules_overlap`) and 172 (`schema_only`). Differences per task, model minus best cheap arm: 7B audit 1.095, interval 0.33 to 1.835, p 0.0003; 7B enforce 0.755, interval 0.255 to 1.3, p 0.0003; Phi audit 1.885, interval 1.11 to 2.585, p 0.0001; Phi enforce 0.865, interval 0.38 to 1.37, p 0.0001. The t interval, all 100 leave-one-out runs and all 20 other resampling seeds agree in each of the four. The 7B file is wrong on 80 of 200 rows and the Phi file on 101; `schema_only` is wrong on 76. The 7B file finds 14 of 66 `arg_mismatch` and flags 14 of 100 clean calls; the Phi file finds 1 of 66 and flags 15.

**H12, supported for the 7B file only.** `ext_qwen7b_q4` flags the failed call alone in 40 of 100 pairs and the passed call alone in 3. `ext_phi4mini_q4`: 22 and 9, p 0.029449, above the corrected 0.00625.

**Second host.** The campaign VM (Intel Xeon, 8 virtual cores, shared) decoded the first 30 tasks of each arm again. Identical strings: 13 of 30 for each arm. Same prediction: 26 of 30 for the 7B file, 30 of 30 for the Phi file. So four of thirty 7B predictions depend on the host. No hypothesis reads the second host and the hosted completions stay the registered ones, as frozen; the 7B totals above are one host's. The second-host session logs record `git_tree_dirty` true and a head of `7af715d`: the VM's working tree held uncommitted documentation while it decoded, and the log reads the head when the session closes. The code and frame it ran were those of `a05b926`.

**What it says.** This is the population the **Open:** of 2026-12-03 asked for, and the answer for these two files under this prompt is the same as before: worse than a rule program, by more than the interval, on both profiles. The author's expectation written into the frozen file was H10 supported, H11 not supported, H12 for the 7B file only. H11 came out worse than that: reversed, not merely unseparated.

**Limits.** The label is the leaderboard checker's verdict against one answer key; nobody audited it and no human label was bought, so H11 measures agreement with that checker at a price. Half of the sample is failed calls by construction, where the frame is 8.6% failed; the totals do not transfer to the frame's base rate. The comparator is the best of seven on the evaluated tasks, which favours it; against the arm chosen on the development sample the enforce difference includes zero for both models (`against_dev_chosen_arm` in the card, descriptive). One prompt, tuned on 24 development tasks at most; one quantisation per model; one leaderboard snapshot; eight generators, one of which contributes no row. Either model may have seen the benchmark in training. The freeze-before-decode order is checkable from the run record; that no evaluation row was looked at before the freeze is still the author's statement.

**Dead ends, kept.** The first prompt layout (one JSON object) was dropped on development rows before the freeze. Three hosted development runs failed before loading a model (47241495992, 47241622058, 47242247004). The commit before the freeze added two `planned:` lines to `docs/HANDOFF.md` that fail the test in `tests/test_gates.py` which holds the planned list to one entry; the lines are removed by the commit that adds the card, so the commits from `7810d1e` through `7af715d` do not pass the full suite and the head does.

**Effort.** Observed, from the manifests. Hosted: 8902.0 CPU-seconds, 113332 prompt tokens, 7200 completion tokens, peak resident memory 8017.2 MB for the 7B file; 5663.0 CPU-seconds, 111980 and 8794 tokens, 4418.1 MB for the Phi file. Second host: 8000.0 CPU-seconds, 17103 and 1146 tokens for the 7B file; 7665.2 CPU-seconds, 16928 and 1385 tokens for the Phi file, on a machine under other load. No GPU, no paid call, no human label.

**Open:** whether a stronger reader beats `rules_overlap` and `schema_only` here. Trigger: a decision entry that registers a new arm on these rows, with a human audit of a sample of the checker's labels, so that a disagreement with the key can be told from an error.


## 2026-12-04 — Corrective: protocol 1.3 dev-chosen readings and split-text overlap are explicit

**Corrects:** independent verification finding F1/F2/F3 on the first 1.3 result branch. No registered verdict, frozen file, completion, frame row or decode is changed; this is a disclosure and documentation correction only.

**Decision.** The README's 1.3 paragraph now states, in the same passage as the H11 verdict, that the descriptive dev-chosen-arm reading on enforce includes zero for both model files even though the registered verdict is `reversed`. `EXTERNAL13_CARD.json` carries `registered_verdict_disagreement` beside each descriptive reading, and `tests/test_claims.py` binds the sentence to the card. The same paragraph discloses exact question-text overlap: 41 evaluation questions repeat a development-question text, 7 of them are in the matched sample, 44 texts repeat inside the evaluation frame, and the sample has 92 distinct texts. Those counts are computed in the card under `question_text_duplicates`; the split remains by item id as frozen, so they are a limitation, not a relabelling. `docs/ARCHITECTURE.md` now exports the same `PYTHONPATH` the Makefile exports before its outside-arm commands, because the documented commands otherwise fail with `ModuleNotFoundError`. Two tests now pin the split byte `0x55` and the `missing_optional` label mapping, closing the two validation-only mutation gaps the verifier demonstrated.

**Why.** The 1.2 corrective entry says a method-dependent `reversed` verdict cannot be printed bare. The 1.3 card carried the dev-chosen reading but the README omitted it, repeating the fault. The overlap counts do not change a registered outcome; the verifier's post hoc clustering by text left all four H11 tests reversed, and that clustering is not added as a new analysis here.

**Effort.** Observed: no model call, no paid call, no human label. One card regeneration and test run only.


## 2026-12-04 — Corrective: the 1.3 disagreement is in the verdict sentence and Status row

**Corrects:** second-pass independent verification finding B1/N1/N2 on `4c2e51a`. No registered verdict, frozen file, completion, frame row or decode is changed.

**Decision.** The dev-chosen-arm disagreement is now part of the same README sentence as the H11 verdict, as the frozen protocol requires, and the 1.3 Status row repeats the caveat rather than printing the verdict bare. `tests/test_claims.py` requires that caveat in both places and checks it against `registered_verdict_disagreement` in the card. The split rule is pinned at the boundary item `multiple_3`, not only through the constant, and the whole checker-error-to-class table is pinned.

**Effort.** Observed: no model call, no paid call, no human label. Documentation and tests only.

## 2026-12-05 — Protocol 1.4 frozen: one stronger local reader, two prompts, fixed comparators, prevalence weighting, and a blinded label audit

**Decision.** `docs/PRE-REGISTRATION-1.4.md` revision `1.4.0` is frozen before the 14B reader is run on any evaluation task and before any hand-audit label is written. It reuses exactly the 200 protocol 1.3 matched evaluation tasks. It registers two prompt arms of one pinned public Qwen2.5-14B-Instruct Q4_K_M file, fixes `schema_only` and `flag_nothing` as the comparators, makes the prevalence-weighted estimand the only H13 estimand, and fixes a 50-row blinded hand-audit rule. Every figure is post hoc with respect to protocols 1.0, 1.1, 1.2 and 1.3. No earlier protocol or card is edited.

**Rationale.** Protocol 1.3 separated cheap rules from two small readers but could not say whether the loss was reader strength, prompt sensitivity, or the artificial 50% failure prevalence. The comparator was also chosen after evaluation on the sampled tasks and the checker labels were unaudited. Holding the tasks fixed is weaker than a fresh population but is the smallest coherent refinement: it removes task sampling as a confound and prices the exact reader change.

**Evidence.** The freeze commit's path list is this file and `docs/PRE-REGISTRATION-1.4.md` only. The analysis module, prompt module, decode script, tests, workflow and a pre-result `EXTERNAL14_CARD.json` with unmet model and audit claims landed in earlier commits on this branch. The card's only numbers before the freeze are the already-public frame counts, the fixed comparator outputs, and the prevalence weights; its model and audit blocks are unmet. No 14B completion on an evaluation task exists in the tree.

**Alternatives rejected.** Drawing new BFCL tasks: that would make the result incomparable with the 1.3 loss without answering whether a stronger reader changes it. Picking the best cheap arm after the fact again. Treating the matched 50% failure rate as a natural prevalence. Editing protocol 1.3. Waiting for a second human reader and doing no audit at all: the one-reader limit is registered instead of hidden. Downloading a second large model: the design deliberately fixes one strong reader and two prompts rather than starting an unbounded sweep.

**Open:** every model-arm and audit claim of protocol 1.4. Trigger: the two full pinned completions files and the 50 hand labels exist, and `EXTERNAL14_CARD.json` is rebuilt.

## 2026-12-05 — Protocol 1.4 audit deviation: the reader is an agent, not a human

**Decision.** The 50-row audit is performed manually row by row by the implementation agent, not by a human reader. This is a deviation from `docs/PRE-REGISTRATION-1.4.md`, which registers one human reader. The registered human-audit claim stays unmet. The agent audit is post hoc descriptive evidence only: it does not replace checker gold labels, does not satisfy the registered audit requirement, and must be described as agent-generated wherever reported. The blinding, deterministic sample, label schema, agreement statistics and audited-subset rescore are unchanged. Audit labels are still written before any protocol 1.4 completion is inspected or scored.

**Rationale.** The round is cloud-only and no human reader is available to the implementation agent. Fabricating a human label would be worse than narrowing the evidence. An agent row-by-row audit still checks whether checker labels are obviously implausible, but it is not independent human validation and may share the implementer's interpretation errors.

**Evidence.** This entry is dated before `evidence/external14/audit/labels.jsonl` exists and before any 14B completion has been read. `docs/PRE-REGISTRATION-1.4.md` is not edited.

**Alternatives rejected.** Calling the agent a human reader. Dropping the audit entirely. Using a model as a second reader and calling it independent human evidence.

## 2026-12-05 — Protocol 1.4 checkpoint: the registered VM decode is resumable but not finished

**Decision.** The registered `ext14_qwen14b_q4_p13` decode is stopped at a validated exact-prefix checkpoint of 40 of 200 rows. This is not a result and is not scored. `ext14_qwen14b_q4_p14` has not been started on the VM. Both model-arm claims remain unmet in `EXTERNAL14_CARD.json`; the checkpoint is surfaced under `checkpoints` so the partial file cannot be mistaken for evidence. The frozen protocol is not edited.

**Order of events.** The audit labels were written before the successful decode process started. The first direct decode command failed before any completion because it lacked the repository `PYTHONPATH`; it produced no result. The Makefile command then ran with `nice -n 10` and 3 inference threads. After audit labels were committed, the first few raw completions were inspected only for JSON/shape quality control; no task loss, hypothesis, arm comparison or partial score was computed. The checkpoint decision was driven by measured CPU cost and the shared-VM resource constraint, not by a score. A hosted reproduction had already been started as descriptive evidence before that inspection and does not replace the registered VM decode.

**Evidence.** The first closed session decoded 36 rows with 6084.7 CPU-seconds, 20883 prompt tokens, 1444 completion tokens and peak RSS 15708.9 MB. A resume test advanced the same file from 36 to 40 rows, validating exact-prefix resume. The tail session was hard-interrupted after row 40 before its session record closed, so the exact CPU/tokens of rows 37-40 are unlogged and are not estimated. The committed checkpoint file has SHA-256 `536a6dbeaf21d3c7310528b484e916debf805b8497dae457be9f6204cb08d985`, has no duplicate task id, has only string completions, and its task ids are exactly the first 40 ids of the registered task list. No manifest exists, so the card loader ignores it as a model arm.

**Consequence.** Resume, if continued, must use the same arm, same VM-compatible command and existing file: `nice -n 10 make external14-decode ARM=ext14_qwen14b_q4_p13 GGUF=/tmp/proctor-r12-model/qwen14.gguf`. The file must not be restarted, concatenated by hand, truncated, or scored until all 200 rows and a pinned manifest exist. If a host change is ever proposed, it requires another dated decision before scoring.

**Effort.** Observed model effort is the closed-session figure above. No GPU, no paid API, no paid label and no human label. Validation effort is reported in the round report, not here as elapsed time.

## 2026-12-05 — Corrective, post hoc: protocol 1.4 provenance enforcement, reconciliation, and blind export

**Corrects:** round-12 verification blockers B1-B4. `docs/PRE-REGISTRATION-1.4.md` is not edited. No completion, session log, label, comparator, estimand, hypothesis or registered verdict is changed. The enforcement is corrective and post hoc with respect to the frozen protocol.

**Decision.** The decode script now verifies the pinned GGUF SHA-256 before importing or loading `llama_cpp`, records the actual file hash in each new session and in the manifest, freezes the registered token limit, context, temperature, sampler seed and VM thread count, and requires an explicit `--descriptive-hosted` role for the hosted reproduction at its fixed hosted thread count. The card loader admits registered evidence only when those decode parameters, the actual file hash, the evidence role, task order, completion hash, prompt/schema hashes, session provenance, effort arithmetic and session reconciliation all match. A hosted artifact is loaded only through the separate descriptive hosted path and cannot be admitted as registered VM evidence.

**Decision.** New session records carry start/end git head and dirty state, the first/last task position, start/end task indexes, decode parameters and model-file hash. A manifest is refused when closed session intervals cannot account for completion rows without unknown, overlapping or out-of-range sessions. When rows outside closed sessions remain, the manifest and card carry their positions and task ids mechanically and the effort sums remain limited to closed sessions. The already-disclosed p13 checkpoint facts are encoded as corrective provenance: the first closed legacy session started at row 1, rows 37-40 were written by a session that never closed, and the resumed legacy process started at row 41. This records the gap; it does not estimate the missing cost.

**Decision.** `dump --blind` now emits opaque task ids in a deterministic shuffled order and requires a private scoring mapping written outside the repository. `score --blind-map` resolves those ids mechanically. This is file/procedural blinding only, not cryptographic secrecy, because the underlying benchmark rows are public. Scoring a pair-incomplete subset still prints the descriptive arithmetic but now carries an explicit warning that the prevalence weights are registered for complete matched pairs.

**Rationale.** A pinned hash and decode parameters that are only declared can be bypassed accidentally or deliberately; a manifest that silently drops interrupted-session effort underreports cost; an id containing generator and item identity is not blind even when separate label fields are omitted. These corrections tighten enforcement without moving the registered population, arms, comparators, estimand, hypotheses or stopping rule.

**Effort.** Observed: no model call, no paid call, no human label, no edit to the active completions file or session log. Validation effort is reported in the round corrective report rather than here as elapsed time.

## 2026-12-05 — Protocol 1.4 p13 completion repair: one duplicate row removed after process exit

**Decision.** The completed `ext14_qwen14b_q4_p13` completion file is admitted for manifest generation only after one byte-identical adjacent duplicate row is removed. This is a mechanical repair of a known writer race, not a score, label, task, hypothesis, or protocol change. `docs/PRE-REGISTRATION-1.4.md` is not edited. The p13 model-arm claim remains unmet until the card is rebuilt and independently verified; the p14 arm remains in progress.

**Order of events.** The two writer processes that caused the race were detected earlier; the second writer was stopped and the first was allowed to finish because its output was exact-prefix resumable. The first process exited at the end of the registered task list. No completion file was edited while any writer was active. Before repair the file had 201 lines and SHA-256 `96bbf55be3fa78870cc63877bdc7c478df317e57395cad5a5a386486901caf70`. Lines 41 and 42 were byte-identical duplicates for the same task. Removing line 42 produced 200 lines with SHA-256 `f23bd3de04371f828db6c2fc934af9709c8df44f5f924d29cca0c6339141cd74`; independently parsing the task ids showed exact equality with the registered 200-task order. The pre-repair file and session log are preserved outside the repository in the campaign evidence directory. The corrected no-remaining-work decode path then wrote `manifest.json` without further inference.

**Evidence reconciliation.** Two closed sessions exist. The first covers rows 1-36. Rows 37-40 remain the already-disclosed unlogged rows and are carried mechanically as unlogged; their cost is not estimated. The second closed session covers rows 41-200 and records 27730.2 CPU-seconds, 90517 prompt tokens, 6695 completion tokens and 6776.7 wall seconds under shared-VM load. The manifest effort totals only closed sessions: 33814.9 CPU-seconds, 111400 prompt tokens, 8139 completion tokens, 8281.7 wall seconds, peak RSS 15708.9 MB, 0 USD, no GPU. The second session was written by the pre-correction process and therefore lacks the new start/end git provenance fields; the loader permits that only for the two disclosed legacy p13 sessions. The active model file hash was independently observed as the registered hash before future inference enforcement was added.

**Consequence.** Any future audit must use the deduplicated file hash above. The duplicate line itself is not evidence of an additional completion because it was byte-identical to the adjacent row. The p14 decode now runs under the corrected script, which enforces the registered GGUF hash before model load and writes the new provenance fields.

## 2026-12-05 — Corrective, post hoc: hosted run 47540116665 is archived but unadmitted

**Corrects:** round-13 verification blocker 1. `docs/PRE-REGISTRATION-1.4.md` is not edited. No completion row, session row, label, hypothesis, estimand, comparator or registered verdict is changed.

**Decision.** GitHub Actions workflow run `47540116665` completed successfully with two decode jobs and two artifacts, one for `ext14_qwen14b_q4_p13` and one for `ext14_qwen14b_q4_p14`. Both zip artifacts were retrieved. They were produced from checkout `f5130bc5d9902ec9dae2cc4c18369efccc20aeab`, before corrective harness commit `2eb5727522367579bd62cf907eab37523e7d0e80` added the strict hosted provenance bindings. Because they predate that correction, they fail the current bindings and are archived byte-for-byte under `evidence/external14/hosted_run_47540116665_unadmitted/` as legacy unadmitted descriptive artifacts. They are not strict hosted reproductions, not registered VM evidence, not scored, and not inputs to any hypothesis or prompt comparison. In particular, the hosted p14 artifact does not complete the registered VM p14 arm and does not alter the active registered p14 decode or its partial evidence directory.

**Exact missing bindings.** For each artifact the card now prints the same six failure classes: absent `manifest.evidence_role`; absent `manifest.decoding.threads`; absent top-level `manifest.model_file_sha256`; absent `manifest.effort_reconciliation`; absent `manifest.effort.unlogged_rows`; and a session record lacking `completion_tokens`, `cpu_seconds`, `decoding`, `end_task_index_exclusive`, `first_task_id`, `git_head_end`, `git_head_start`, `git_tree_dirty_end`, `git_tree_dirty_start`, `last_task_id`, `model_file_sha256`, `peak_rss_mb`, `prompt_tokens`, `start_task_index` and `wall_seconds`. Retrofitting those fields would manufacture provenance rather than preserve it.

**Evidence.** Retrieved zip SHA-256 values are `039d2f550efd88b7cb901cc4123c645fd47134afb937e88a375edf27a2efe5a9` for p13 and `ef89eeb1228a6675b8b4e41a83b624dac908f85a57dd7425f09ff5386ab1be64` for p14. The original zip files are archived beside their byte-preserved extracted trees. The archived extracted completion files have 200 lines each and SHA-256 values `1c6c9ecc10b2c32c58b651a3e893f9b8e08cf9b964b028e81ff812a34d8def04` for p13 and `54eea051c120fa13a390badaa4e48da32fb7b632a26256659f7664c2fdc3a4f3` for p14. The archived manifest and session hashes are in `EXTERNAL14_CARD.json` under `hosted_run_accounting`, together with row counts and the missing-binding list. That accounting block compares no completion text and computes no loss.

**Alternatives rejected.** Admitting the artifacts as strict hosted reproductions despite missing provenance; editing or synthesizing the missing fields; silently discarding a completed public measurement; using the hosted p14 rows as registered evidence; claiming VM p14 completion. Each alternative either weakens the gate, manufactures provenance, hides a measurement, or misstates what the registered VM arm did.

**Effort.** This correction used no model inference, no GPU, no paid API and no paid or human label. Validation CPU effort is reported in the corrective round report rather than as elapsed time.

## 2026-12-05 — Corrective, post hoc: the duplicate row does not resolve writer provenance or total effort

**Corrects:** the final inference in the 2026-12-05 p13 completion-repair entry above, which is preserved rather than deleted. `docs/PRE-REGISTRATION-1.4.md` is not edited. No completion row, session row, label, hypothesis, estimand, comparator or registered verdict is changed.

**Decision.** Byte identity of the removed adjacent duplicate removes ambiguity about which completion content was admitted for that task. It does not prove the absence of duplicate inference, does not establish which writer process produced the admitted row, and does not account for duplicate or abortive work performed by the stopped writer. Under deterministic decoding, two independent writer processes decoding the same pinned task with the same parameters are expected to produce byte-identical text, so byte identity is not evidence that only one inference occurred. No positive evidence exists here that the duplicate was merely a file-write duplication rather than repeated inference.

**Effort correction.** All p13 effort figures are closed-session effort only. They exclude rows 37-40, and they also exclude any unlogged duplicate or abortive writer work. They are not total inference effort. The manifest's mechanical reconciliation remains correct for closed sessions, but no missing effort is estimated. This correction narrows the meaning of the effort figures; it does not weaken admission of the completion content, because either writer would have been decoding the same pinned task under the same parameters and the admitted file is exactly ordered and hash-pinned.

**Alternatives rejected.** Treating byte identity as proof of one writer or one inference; deleting the earlier entry rather than correcting it; estimating the stopped writer's cost; discarding otherwise exactly bound completion content because writer provenance is uncertain.

**Effort.** This correction used no model inference, no GPU, no paid API and no paid or human label.

## 2026-12-06 — Protocol 1.5 frozen and its fresh frame is built before decode

**Decision.** `docs/PRE-REGISTRATION-1.5.md` revision `1.5.0` was frozen in its own commit before the fresh frame was built, before any protocol-1.5 completion exists, and before any fresh arm outcome was scored. The frozen population is BFCL v4 `live_simple` and `live_multiple` at the pinned public commits, the bounded eight-generator continuity set, parseable single calls only, all eligible scenario/duplicate-text clusters, and generator-counterbalanced greedy pairs. The fetched input manifest is pinned in `evidence/external15/SOURCES.json`; the deterministic frame is committed under `evidence/external15/eval/`; `EXTERNAL15_CARD.json` is a pre-result card. No earlier protocol or card is amended.

**Order of events.** The freeze commit contained the pre-registration only. Implementation, input fetch, frame construction and validation came after it. Aggregate frame/sample counts and the task-list hash may be printed in the pre-result card under the frozen protocol. No model inference was run, no model completion exists, and no per-row fresh outcome was inspected for design adaptation. Cheap comparator and pair-control outcomes are not computed by the card until at least one strictly bound model artifact exists; this is an implementation-side conservative ordering, not a change to any frozen estimand or hypothesis.

**Implementation facts.** The pinned production frame differs from the excavation probe because the frozen narrow XML decoder is literal and because upstream structural exclusions are classified before local decode agreement. The exact frame, not the probe, is the population: 1,248 frame items, 8,414 admitted rows, 536 paired tasks in 268 clusters, task-list SHA-256 `9dab69404a1f9f75008987aefc7de63f70b5e4a0ed54746758ca344d2d7bb15b`. These are aggregate frame facts copied from `EXTERNAL15_CARD.json`, not model evidence.

**Corrective scoring-relevant defects fixed in the same implementation.** A blocked judge now exits nonzero with a structured JSON error and a matching `BLOCKED.json`; a foreign intent in the oracle raises a deliberate `ValueError` instead of an incidental `KeyError`; stale protocol-1.4 completion/handoff text is corrected. These changes do not alter a frozen protocol, population, hypothesis, label, completion, or earlier card.

**Open:** both protocol-1.5 model arms, the registered human audit, every H15/H16 test, and all cheap-arm outcome blocks. Trigger: the frozen frame remains byte-identical, p13 is fully decoded and strictly bound before p14 starts, both decode manifests exist, and the card regenerates.

## 2026-12-06 — Protocol 1.5 deviation: limited pre-freeze row inspection is disclosed, not erased

**Corrects:** the blanket knowledge statement in `docs/PRE-REGISTRATION-1.5.md` and the implementation entry above. The frozen file is not edited.

**Deviation.** Before the protocol-1.5 freeze commit, the implementation agent opened a small number of pinned upstream rows directly to establish file shapes: the first `live_simple` question row, three possible-answer rows, five GPT result rows, two score rows including one detailed failure row, eight Falcon result strings, and ten `live_multiple` ids. Those inspections included individual request/call/checker content. They were shape and parser verification, not model evidence, loss scoring, hypothesis inspection, confusion analysis, sampling, or arm selection; nevertheless they make the frozen statement that no individual fresh completion or per-row outcome was inspected before freeze too broad as written.

**Consequence.** Protocol 1.5 remains fresh with respect to proctor's prior analyzed model evidence, but it is not a perfectly blind prospective replication. The deviation is a limitation on every protocol-1.5 result. No population, generator, cluster, pair, prompt, arm, cost ratio, test, stopping rule, or exclusion was changed after the first post-freeze aggregate frame count was seen. Post-freeze parser debugging used aggregate counts and type/shape counters only.

**Alternatives rejected.** Rewriting the local freeze commit before pushing and thereby hiding the inspection; abandoning an otherwise usable fresh population without saying why; treating the inspection as harmless because it was small. The deviation is recorded instead.

## 2026-12-06 — Protocol 1.5 harness closure before first inference: session-log and dropped-frame bytes are bound too

**Corrective implementation fact, still before any model inference.** The first harness draft already refused foreign files, hash mismatches, task-order mismatches and unlogged rows, but it did not compare `sessions.jsonl` byte-content semantically against the session objects embedded in `manifest.json`, and `frame_sha256` covered only `items.jsonl` and `traces.jsonl`. Those gaps were closed before the first inference: the strict loader now requires the session log to equal the manifest's session list, requires the manifest `n` and `split` fields to match the frozen row set, and binds all three frame artifacts. The dropped-exclusion artifact SHA-256 is `2bcf8786715d1efddf998bfdf6a866610cd23cf5a58a42e1f18402e465e626ad`.

This is a binding tightening, not a population, prompt, sampling, estimand, test, stopping-rule or outcome change. It is recorded because it is stricter than the first implementation entry's description.

## 2026-12-05 — Corrective, post hoc: hosted admission cannot inherit the p13 legacy waiver

**Corrects:** the round-13 verification future-gate issue about the two disclosed p13 legacy session waivers. `docs/PRE-REGISTRATION-1.4.md` is not edited. No completion row, session row, label, comparator, estimand, hypothesis or registered verdict is changed.

**Decision.** Before any corrected hosted artifact is admitted, the two p13 legacy session-start and provenance waivers are scoped to `registered_vm` evidence only. A descriptive hosted artifact never inherits them. The earlier archive wording about a session record lacking fields is also narrowed here: the strict loader reads the embedded `manifest.sessions` objects, so that wording refers to those embedded objects, not to every field of the separate raw `sessions.jsonl`. The legacy archive remains excluded because it was produced from a checkout that predates the strict provenance harness; the exclusion is a code-version provenance decision, not a claim about which job happened to finish first in calendar time.

**Evidence.** A regression test strips positional session provenance from two otherwise bound synthetic p13 artifacts. The registered VM loader still admits the one carrying the disclosed legacy role under the waiver; the hosted loader rejects the hosted-role copy. Corrected hosted artifacts have explicit positional provenance and do not rely on any waiver. This enforcement changes no registered completion, no legacy archive admission decision, and no score.

**Effort.** This correction used no model inference, no GPU, no paid API and no paid or human label.

## 2026-12-05 — Protocol 1.4 p14 completion and corrected hosted reproduction accounting

**Decision.** The registered `ext14_qwen14b_q4_p14` decode is complete and is admitted as registered VM evidence. Both protocol 1.4 model-arm decodes are now complete; the registered human audit remains unmet and the agent audit remains descriptive. `docs/PRE-REGISTRATION-1.4.md` is not edited. The corrected hosted artifacts are admitted only as descriptive hosted reproductions. Legacy run `47540116665` remains archived and unadmitted, and no legacy row is mixed with either registered or strict hosted evidence.

**Independent p14 validation before commit.** No registered p14 decoder process remained active. `evidence/external14/eval/ext14_qwen14b_q4_p14/completions.jsonl` has exactly 200 rows, exact registered task order, no duplicate task id, and only string completions; SHA-256 `e8e743d81bdbdf44dcad7f15c2ab88e52b4188271016b7aaeb542e3705074756`. `sessions.jsonl` has SHA-256 `91fec972a334d472be3b1e2f226f3ca77784f0ea2bb3ec7f4a085079d6ab07ba`; `manifest.json` has SHA-256 `95474374a887ea85b5f0bdbcb20facc5773a6cf86444489788975f8245a709fd`. The strict loader accepts the folder. No duplicate or unreconciled row existed, so nothing was repaired.

**p14 session and effort provenance.** One closed session covers start index 0 through end index 200, all 200 rows; reconciliation is closed with 0 unlogged rows. Closed-session effort is 27260.7 CPU-seconds, 95732 prompt tokens, 2553 completion tokens, 5830.9 wall seconds, peak RSS 15653.4 MB, 0 USD, no GPU. The evidence role is `registered_vm`, the model-file hash is the registered `e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008`, and the decode binding is 3 threads, context 4096, at most 200 completion tokens, temperature 0 and sampler seed 0. The session records kernel niceness 19; the session log does not independently retain the launch command. It started at 2026-12-05T19:09:35Z and ended at 2026-12-05T20:46:55Z.

**Exact git provenance limitation.** The p14 session start head is `2eb5727522367579bd62cf907eab37523e7d0e80` and the end head is `4c79d6f1e5f09a997e4ac66291a62537cec87950`; `git_tree_dirty_start` and `git_tree_dirty_end` are both true. The exact dirty file list was not recorded. End dirty is expected at minimum because evidence is written inside the repository, but start dirty occurred before this arm's first completion and cannot now be decomposed. The start and end heads differ because p13 evidence/accounting commits landed during the decode; their committed diff does not edit the prompt modules, decode script or protocol 1.3 frames, although it does edit `eval/proctor_eval/external14.py` scoring/accounting code. Because the tree was dirty at both endpoints, the two head hashes do not by themselves prove a clean source tree during inference. This limitation is recorded rather than treating the registered VM run as a clean-checkout reproduction.

**Corrected hosted run.** GitHub Actions run `47560403738` completed successfully at 2026-12-05T21:07:16Z from checkout `2eb5727522367579bd62cf907eab37523e7d0e80`; both decode jobs concluded success. Artifact `15953580279` (`external14-ext14_qwen14b_q4_p13`) downloaded as zip SHA-256 `062b57c635e09a1026e0c6e43a74da3774f8e85e54626122434e4fcbbf8bbc91`; artifact `15952829119` (`external14-ext14_qwen14b_q4_p14`) downloaded as zip SHA-256 `7e1f02346702df2a0593419dbdabb162874804d1e07d59351dff2f1c0e0c8199`. Every extracted zip member matched its zip bytes. Each artifact's `DECODE_REQUEST.json` is byte-identical to the tracked request and is not duplicated in the evidence folders. The three evidence files of each artifact were copied byte-for-byte, without alteration, to `evidence/external14/eval/<arm>_hosted/`.

**Strict hosted validation.** Both copied artifacts satisfy the strict hosted bindings: role `descriptive_hosted_reproduction`, 4 threads, registered model hash, explicit session provenance, clean start/end git state at `2eb5727522367579bd62cf907eab37523e7d0e80`, 200 rows in exact order, closed reconciliation with 0 unlogged rows, and matching effort arithmetic. The registered-evidence loader rejects both hosted folders. Strict hosted file hashes are: p13 completions `1c6c9ecc10b2c32c58b651a3e893f9b8e08cf9b964b028e81ff812a34d8def04`, sessions `e3d6bd8afa09b70b0f8b5ad230ba257a62bd2f795fdcf3073affa603ad45cc6b`, manifest `d6bbd420b3934b4eba442630dbe23ac1579697b616cc0e84b0c9f55520d48c37`; p14 completions `55bdf02e3574991fa8be25a2b147d7eaf5227a685d4ba5f49f7f042806b3811b`, sessions `f70128d84c8625fa2433a7d6f08ddc22cc002cd2c6d08618cbe7f68f7d810ba8`, manifest `0568426fd69bb24bc26a6ab3b70c438ae2c6cede15ac2c7eed5c7fb18bf33cdd`.

**Hosted outcome, descriptive only.** Against the registered VM completions, the p13 hosted reproduction has 118 identical completion strings and 184 same-prediction rows out of 200; p14 has 192 identical completion strings and 192 same-prediction rows out of 200. These are host-sensitivity measurements only. They are not registered VM evidence, no hypothesis reads them, and they do not alter the registered completions or scores.

**Consequence.** `EXTERNAL14_CARD.json` is regenerated from the committed evidence. Its registered outcome is cost-profile dependent: across the eight H13 comparisons, two are supported, four reversed and two not separated; both H14 pair controls are supported. The direct-minus-rationale prompt comparison is descriptive, not multiplicity-corrected, and includes zero on both profiles. The p13 enforce second-reading disagreement and p14 enforce second-reading agreement are printed in the card rather than smoothed over. The direct prompt's four distinct completions are disclosed as a decoding-diversity limitation.

**Effort.** Registered p14 inference effort is the closed-session figure above. Corrected hosted inference used 19689.0 CPU-seconds, 113332 prompt tokens and 8202 completion tokens for p13, and 19343.0 CPU-seconds, 95732 prompt tokens and 2633 completion tokens for p14, all at 0 USD and no GPU. Validation CPU effort is reported in the round report rather than as elapsed time. No paid API, no GPU, no paid label and no human label was used.

## 2026-12-06 — Protocol 1.5 pre-inference amendment: H16's primary control is same-item only

**Corrects:** round-15 verification blocker 2 before any protocol-1.5 inference or outcome. `docs/PRE-REGISTRATION-1.5.md` is not edited. This is a dated post-freeze amendment/deviation, and every affected future H16 table or claim carries it.

**Decision.** H15 keeps the exact frozen 536-task generator-counterbalanced paired census in 268 clusters; it is not reduced. H16's primary semantic-reading control now uses only the frozen pairs in which the passed and failed rows have both the same `item_id` and the same question text. That primary analysis subset is 298 tasks in 149 clusters. The other 119 heterogeneous pairs remain inside H15. They may be reported only as descriptive, non-primary pair analyses; they cannot license the words that the reader reads the call.

**Hashes.** The unchanged H15/decode task-id order SHA-256 is `9dab69404a1f9f75008987aefc7de63f70b5e4a0ed54746758ca344d2d7bb15b`. The pre-inference H16 primary subset order SHA-256 is `b8505301fe9ddb40f298aae33927e334a7a6b654842723403134973e2abf413e`. These are analysis-subset hashes, not a change to the frozen frame hashes.

**Consequence.** H16 is less powerful and honestly narrower: it is a within-item semantic correctness control. Generator covariance remains partly intentional counterbalancing and cluster independence remains approximate; the amendment removes cross-request content confounding, not every limitation. No population, label, prompt, cost ratio, H15 estimand, stopping rule, completion or outcome is changed. No model inference has been run.

## 2026-12-06 — Protocol 1.5 pre-inference binding correction: labelless decode input, clean-tree output, runtime and crash rule

**Corrects:** round-15 verification blockers 3, 4 and 5 before any protocol-1.5 inference or outcome. `docs/PRE-REGISTRATION-1.5.md` is not edited.

**Labelless input.** `evidence/external15/eval/decode_tasks.jsonl` is now the frozen decode input. It has 536 rows in the exact H15 task order, SHA-256 `5d54abe381b0f8504853b89fc895df1d066e15dff93bc76375ef6114a6333b23`, and each row has exactly `task_id`, `question`, `tools` and `call`. It has no label, generator, item id, cluster id or checker field. The decode harness reads that file for task content and does not open `items.jsonl`, `traces.jsonl`, `dropped.json` or `SOURCES.json`; labels remain in the separate scoring frame read only by scoring/admission code. Earlier broad wording that the protocol-1.5 harness “never reads a label” is corrected to this precise design. The historical protocol-1.3/1.4 harness wording is also corrected: those scripts put no label in a prompt but did parse label-bearing frames for selection/order.

**Runtime and clean-tree binding.** The registered construction explicitly includes `n_gpu_layers=0`; `llama-cpp-python==0.3.38` is checked before import/use; niceness must be exactly 10. Because POSIX `nice -n 10` is an increment rather than an absolute value, the Makefile invokes `scripts/nice10_run.py`, which adjusts by the difference or fails closed when exact niceness is unattainable. The strict loader binds runtime version, CPU-only mode, every frozen decode parameter, one consistent host identity across sessions, one constant git HEAD across all session endpoints, clean start/end tree flags, and exact niceness. The p14 admission check additionally requires p13 and p14 registered sessions to share the same host identity and constant git HEAD. Because evidence written inside the repository would itself dirty the tree, inference output now must go to scratch outside the repository. Copying a finished artifact into `evidence/` is post-inference publication, not part of the inference interval. This is recorded provenance enforced by artifact admission; it is not proof against an operator deliberately falsifying self-written fields.

**Crash and order rules.** The crash rule is explicitly fail-closed rather than a claim of perfect SIGKILL/power-loss recovery. A graceful interruption that reaches the harness `finally` block closes a session and can resume as an exact prefix. Rows outside closed session records are never deleted, rewritten, estimated or silently resumed over; they make the checkpoint permanently unadmissible with structured `unlogged_rows_fail_closed` accounting. A hard-kill/unlogged-row regression test binds that rule. The card admits p14 only when strict p13 admission succeeds and the first p14 session start is not before strict p13 completion as far as artifact timestamps show. Those timestamps are self-written, so ordering remains recorded provenance rather than independent wall-clock proof.

**Consequence.** The implementation is stricter before inference. It still cannot prove operator non-inspection, prevent deliberate provenance forgery, or recover paid rows after every power-loss corruption mode. No model inference has been run and no outcome artifact exists.

## 2026-12-06 — Protocol 1.5 pre-outcome clarification: cost continuity, planning units and prevalence transport

**Corrects:** round-15 verification blocker 6 before any protocol-1.5 outcome. `docs/PRE-REGISTRATION-1.5.md` is not edited.

**Decision.** Legacy `enforce` loss is `5*fp + 1*fn`. Protocol 1.5 ratio `r=0.2` loss is `1*fp + 0.2*fn`, exactly one-fifth of legacy enforce. The continuity is therefore proportionality up to the positive scale factor 5, not equality in numeric units. Enforce-like planning numbers inherited in legacy units must be divided by 5 before comparison with ratio-0.2 losses; power in effect-size units is unchanged because effects scale too. Audit ratio `r=5` is identical in scale to legacy audit.

**Prevalence limitation.** The prevalence weights are marginal frame weights applied to the outcome-dependent matched-pair sample. They define the weighted matched-pair estimand only. They are not a transport correction to all admitted v4 rows and do not correct generator/category/failure-class mix or conditioning on clusters containing both pass and fail. Future cost-utility language must stay within that estimand unless a separate pre-outcome sensitivity analysis is registered.

**Consequence.** `EXTERNAL15_CARD.json` carries this clarification in its machine-readable `cost_continuity` block. No hypothesis, ratio grid, weight, stopping rule, population, completion or outcome is changed. No model inference has been run.

## 2026-12-06 — Protocol 1.5 provenance documentation correction before inference

**Corrects:** round-15 verification blocker 7. `docs/PRE-REGISTRATION-1.5.md` is not edited.

**Decision.** `NOTICE` now documents the BFCL v4 live question/result derivation, pinned commits, snapshot, transformation, exclusions, attribution and labelless decode-task derivation. `docs/REPRODUCTION.md` now gives exact external15 fetch/frame/check/decode commands and expected hashes. This is documentation only; no source bytes, frame bytes, population, completion, label, hypothesis or outcome changed. No model inference has been run.

## 2026-12-06 — Protocol 1.5 pre-inference strictness correction: foreign artifacts, order resolution, decode-id wording and H16 meaning

**Corrects:** corrective-1 verification blockers before any protocol-1.5 inference or outcome. `docs/PRE-REGISTRATION-1.5.md` is not edited.

**Strict artifact boundary.** The manifest `decoding` object now rejects every key outside the registered decode parameters plus the two explicitly allowlisted descriptive metadata keys `prefix_cache` and `response_schema_sha256`. Arm folders reject foreign directories as well as foreign files. These are admission rules over self-written artifacts, not proof against deliberate operator forgery.

**Order resolution.** Session ordering timestamps must be well-formed UTC second timestamps. Because resolution is one second and timestamps are self-written, p14 is admitted only when its first recorded session start is strictly after the last recorded p13 session end; equality is not sufficient. The decode-time predecessor gate uses the same fail-closed rule.

**Decode-input wording.** `decode_tasks.jsonl` still has exactly `task_id`, `question`, `tools` and `call`, no separate label/generator/item/cluster/checker field, and the prompt does not render `task_id`. The prior wording is narrowed because every current `task_id` string embeds the source item id before the pipe and generator after it. Thus the file is labelless as fields and prompt content, but not information-free to the operator/harness. This limitation is carried in the card rather than hidden.

**H16 meaning.** The primary same-item/same-question correction remains in force, but all 149 primary pairs are different-generator pairs. Any future license keyed by `reader_reads_call_claim_licensed` means only narrow operational discrimination of checker-passed from checker-failed calls within identical-request pairs beyond the enumerated surface baselines. It is not unqualified semantic-reading evidence, human-correctness evidence, or proof that the model understands the call in the ordinary causal sense.

**Consequence.** No population, frame hash, prompt, cost ratio, hypothesis, stopping rule, completion or outcome is changed. No model inference has been run.

## 2026-12-06 — Protocol 1.5 pre-inference evidence-boundary correction: shared strict admission, canonical timestamps, unambiguous JSON and filesystem types

**Corrects:** corrective-2 verification blockers before any protocol-1.5 inference or outcome. `docs/PRE-REGISTRATION-1.5.md` is not edited.

**Shared pre-inference boundary.** The p14 decode-time predecessor gate now calls the same label-free strict artifact validator used by scoring admission, rather than maintaining a weaker partial checklist. Before p14 inference it therefore rejects foreign decode keys, missing or wrong prompt/schema/model/frame/source/task bindings, manifest/session-log inconsistency, malformed session provenance, foreign files, foreign directories, symlinks, broken symlinks and nonregular filesystem entries. The arm-folder scan is recursive and type-explicit; only the three canonical root files `manifest.json`, `completions.jsonl` and `sessions.jsonl` may be regular non-symlink files. These remain bindings over self-written artifacts, not proof against deliberate operator forgery.

**Unambiguous evidence parsing.** Manifest, session-log and completion JSON parsing rejects duplicate object keys at every nesting level through a strict object-pair hook. Admission no longer depends on JSON parser last-key-wins behavior. The two decoding metadata fields are constrained rather than arbitrary channels: `prefix_cache` must be exactly the fixed explanatory scalar written by the harness, and `response_schema_sha256` must be exactly the prompt arm's registered schema digest in both manifest and session provenance when present; the manifest must carry both metadata fields.

**Canonical time order.** Every session `started_utc` and `ended_utc` must exactly match the fixed-width zero-padded UTC-second shape `YYYY-MM-DDTHH:MM:SSZ`; near misses that `strptime` would otherwise accept are malformed. All timestamps are parsed before endpoints are selected, and endpoints are chronological rather than lexicographic. A session may not end before it starts. A session containing tasks must end strictly after it starts at the one-second evidence resolution; an empty resume session may start and end in the same second. p14 remains admissible only when its first recorded session start is strictly after the last recorded p13 completion, with equality rejected. The pre-inference gate compares the current whole second on the same one-second resolution, so a microsecond fraction cannot turn equality into apparent ordering. Timestamps remain self-written provenance, not independent wall-clock proof.

**H16 limitation carried with the license.** The generator/style covariance warning is now inside the machine-readable H16 license object itself: all 149 primary pairs are different-generator pairs. Any future license remains only narrow operational discrimination of checker-passed from checker-failed calls within identical-request same-item pairs beyond the enumerated surface baselines under the frozen sign-test/control rule. It is not human-validated correctness evidence, real-agent competence evidence, causal or unqualified semantic-reading evidence, or perfectly blind evidence. Decode-input blindness also remains imperfect because task identifiers embed source item id and generator even though identifiers are not prompt content.

**Consequence.** This is a pre-result harness correction only. No frozen frame byte, population, prompt, label, cost ratio, hypothesis, stopping rule, completion or outcome is changed. No model inference has been run and no protocol-1.5 outcome artifact exists.

## 2026-12-07 — Protocol 1.5 output publication, later demoted; H15 is numerically cost-ratio dependent and H16 is not licensed

**Superseded status.** This entry records what was initially published before the batch-thread violation was identified. The corrective entry below demotes the outputs to post-hoc descriptive non-registered evidence; nothing in this entry may now be read as registered or confirmatory protocol-1.5 model-arm evidence.

**Decision as initially recorded.** The two completed scratch artifacts were loaded before publication with the then-current `proctor_eval.external15.load_arm` on the registered eval sample, then copied byte for byte into `evidence/external15/eval/`. Each arm has exactly 536 completion rows in the registered order, manifest `n=536`, zero unlogged rows, explicit closed-session reconciliation, one session, and no binding failure under that then-current loader. The p13 completions SHA-256 is `9c6db7f589e5c0c1d98ddaf92741b9940f4a01c2e2aa8b84321e0d3de88e37cb`; the p14 completions SHA-256 is `27e00282161cc4480ba4c7c263bc9999e745fc5e30309d9c568f8ec7b8f4b42d`. The artifact timestamps satisfy the frozen p13-before-p14 order rule as recorded provenance. They remain self-written provenance, not independent wall-clock proof. No prompt, model, task, completion, session or manifest byte was tuned, repaired or rerun.

**Post-outcome publication correction.** The first regenerated card computed the H15/H16 outcomes but its writer failed to copy the already-computed `models` mapping into the JSON card. That omission was fixed after outcomes existed, so this paragraph is the required dated disclosure. The correction changes publication completeness only: in the before/after cards every key outside `models` is exactly equal as parsed JSON, including every test, comparator, cheap control, sample, frame, order, limitation and unmet block. No outcome was recomputed against a changed hypothesis or altered evidence byte.

**H15 numerical result as initially published; now descriptive only.** On the prevalence-weighted ratio-0.2 enforce-continuity scale, `schema_only` scores 0.113932, `flag_nothing` 0.109272, p13 0.311883 and p14 0.427353. On ratio-5 audit, `schema_only` scores 2.591615, `flag_nothing` 2.731788, p13 1.884359 and p14 2.056727. Supported means lower model loss than the named comparator under the frozen bootstrap/sign-flip rule; reversed means higher loss. Across the 24 H15 comparisons, 8 are supported, 10 reversed and 6 not separated at 99.81% cluster intervals. By arm, p13 is supported in 5, reversed in 4 and not separated in 3; p14 is supported in 3, reversed in 6 and not separated in 3. All 8 comparisons at ratios 0.2 and 0.5 are reversed; all 4 ratio-5 comparisons are supported. At ratio 1, p13 is not separated from either comparator while p14 is reversed against both. At ratio 2, p13 is supported only against `flag_nothing` and p14 is not separated from either comparator. At ratio 3, p13 is supported against both comparators while p14 is supported only against `flag_nothing`. The result is therefore cost-ratio dependent, not a blanket win.

**Uncertainty examples.** Against `schema_only`, the ratio-0.2 difference is 0.197951 with interval 0.101366 to 0.295303 for p13 and 0.31342 with interval 0.201345 to 0.425913 for p14. Against `schema_only`, the ratio-5 difference is -0.707257 with interval -1.013317 to -0.41709 for p13 and -0.534889 with interval -0.867567 to -0.230176 for p14. Intervals resample whole matched cluster pairs and are one family of 26 tests at family-wise alpha 0.05. The exact endpoints for every ratio/comparator pair are in `EXTERNAL15_CARD.json`.

**H16 negative control result.** The same-item sign test is positive for both models: p13 flags 52 failed-only and 8 passed-only pairs, exact p `5.205691473372798e-09`; p14 flags 45 failed-only and 10 passed-only pairs, exact p `2.0572645155203517e-06`. The cheap `rules_literal` surface control nevertheless has signed-pair excess 56, exceeding p13's 44 and p14's 35. Under the frozen control rule the reader-reads-call claim is not licensed for either arm. This is not semantic-correctness evidence, human-validation evidence, real-agent competence evidence or causal evidence; all 149 primary pairs remain different-generator pairs.

**Output shape and effort.** Both arms have 0 parse misses. Nonempty predictions occur on 166 p13 rows and 200 p14 rows. p13 emitted 471 distinct completions and p14 emitted 4, so the direct arm's decoding diversity is narrow. Closed generation-loop effort recorded in the preserved manifests is 176778.4 CPU-seconds, 473170 prompt tokens and 23243 completion tokens for p13, and 120663.7 CPU-seconds, 426002 prompt tokens and 7161 completion tokens for p14, at 0 USD with no GPU. Publication measurement is separate from decode effort and is reported in the round report; no inference is included in it.

**Consequence as initially recorded.** `EXTERNAL15_CARD.json` became a numerical result publication, and README/HANDOFF/REPRODUCTION claims were bounded to it; the corrective entry below supersedes that status and the card is now a demoted descriptive analysis card. The registered human audit remains unmet because the audit labels file does not exist. The checker label source is not human-validated ground truth; prevalence weighting is not transport to all admitted rows; decode-input blindness is imperfect; the limited pre-freeze inspection deviation remains in force. No semantic correctness or human validation is claimed.

## 2026-12-07 — Corrective, post hoc: protocol 1.5 model outputs are demoted for the batch-thread violation

**Corrects and supersedes:** the immediately preceding protocol-1.5 result-publication entry wherever it calls the two model arms registered protocol-1.5 evidence. `docs/PRE-REGISTRATION-1.5.md` is not edited. No completion, session, manifest, frame, prompt, label, hypothesis, comparator or outcome byte is changed.

**Violation.** The decode harness passed `n_threads=3` but omitted `n_threads_batch` when constructing pinned `llama-cpp-python==0.3.38`. In that runtime the omitted batch/prompt-processing parameter defaults to the host CPU count. Both recorded hosts had 8 logical CPUs, so the actual computation was generation `n_threads=3` with batch/prompt processing `n_threads_batch=8`. Protocol 1.5 froze 3 threads on the campaign VM and forbade thread-count substitution. The deviation is established by the committed harness and pinned runtime behavior, not merely by operator attestation.

**Consequence.** The two completed output sets are not admissible as registered or confirmatory protocol-1.5 H15/H16 evidence. Because the outputs exist and the frozen stopping rule allowed exactly one decode per prompt, protocol 1.5 cannot silently gain a replacement registered decode. The preserved bytes are retained only as post-hoc descriptive non-registered evidence under the actual mixed configuration. Their negative outcomes are preserved rather than hidden: the ratio-0.2 and ratio-0.5 reversals, the cost-ratio-dependent split, the p14 ratio-1 reversals, the narrow p14 output diversity, and the H16 cheap-control defeat remain printed. No semantic correctness, human validation, real-agent competence, causal claim, or transport beyond the stated estimand is licensed. The registered human audit remains unmet.

**Effort limitation.** The manifest clocks started only after model construction returned. The self-written whole-second timestamp spans therefore leave approximately 39.1 seconds for p13 and 9.5 seconds for p14 outside the measured generation-loop clock scope; those values are bounds derived from the artifacts, not repaired measurements. Reported CPU effort also includes the unintended batch/prompt-processing threads. The model-load omission and batch-thread distortion cannot be corrected after the fact, and no corrected total effort is estimated. Future harness output measures model-load wall/CPU separately and passes `n_threads_batch` explicitly; that correction cannot retroactively improve the round-26 evidence.

**Strict-validation correction.** Completion rows now require exactly `{completion,task_id}`; session, host and effort objects require exact key sets; CPU evidence binds `gpu` to null and `usd` to zero; malformed checkpoint session JSON returns a structured invalid-checkpoint object rather than raising; card and audit-case regeneration checks compare actual bytes. The byte-pinned round-26 artifacts may enter the descriptive analysis only through an explicit compatibility loader that requires their exact three-file SHA-256 values and requires the legacy omission of `n_threads_batch`. This does not weaken registered admission: future strict artifacts must carry `n_threads_batch=3`, exact object shapes, bound CPU cost fields and measured model-load effort.

**Alternatives rejected.** Silently rerunning under protocol 1.5; estimating corrected effort; treating a later bit-identical output as retroactively registered; deleting negative outcomes; editing evidence bytes to say the correct thread count; weakening provenance gates because the deviation was discovered late.

**Effort.** This correction used no model inference, no GPU, no paid API and no paid or human label. Validation effort is reported in the corrective round report rather than as elapsed time.

## 2026-12-08 — Protocol 1.6 freeze and stage-0 census status recorded

**Decision.** Record the status that was missing from this ledger: `docs/PRE-REGISTRATION-1.6.md` froze before outcome inspection at commit `8d0499f41b6b4c86d64bf288fb07e2ededf9edf7`, and the one stage-0 census artifact was committed at `7f794b6a15a9786ddee022fbdb7e82ad1ad8f695`. `docs/PRE-REGISTRATION-1.6.md` is not edited. The artifact verdict `FEASIBLE` means only that the frozen design passed its implementation feasibility gate. It is not model evidence, a discrimination result, a cost endpoint, human-validated wrongness evidence, validation of the trained detector, or transfer evidence.

**Rationale.** The repository already carries the frozen protocol and artifact, but the public status documents omitted them. A status that cannot be seen is easy to overread; a stage-0 feasibility verdict has to carry its cap wherever it is named.

**Evidence.** `evidence/external16/FEASIBILITY.json` has SHA-256 `ad556521ebf495751c75bd25d6b3959104139debde21a0b092aac2ec60a7dbd8` and records 1980 pinned records, 1854 admitted records, 156 clusters, 117 mixed clusters, 116 pair-eligible clusters, 126 structural exclusions, 0 duplicates and 0 missing combinations against a powered requirement of 83 clusters. Its emitted surface is aggregate counts, count-only exclusion reasons, source pins and composite construction digests; `status` is null. The frozen protocol file has SHA-256 `8344fa9bbf7b53cdece50548a21eee4fe34d4ae9ac514eb475e993593d8f8c8d`.

**Alternatives rejected.** Treating `FEASIBLE` as a measurement result; copying its null status into a final-card status field; silently editing the frozen protocol to clarify the later stop.

## 2026-12-08 — Corrective, post hoc: protocol 1.6 is read-only and no inference proceeds under it

**Decision.** Do not implement the adapter, construct decode inputs, decode either reader arm, score comparator outputs, or publish `EXTERNAL16_CARD.json` under protocol 1.6. The frozen protocol, `evidence/external16/SOURCES.json`, and `evidence/external16/FEASIBILITY.json` are read-only. Any tau successor must be a separate pre-registered protocol before outcome use. This entry is post hoc with respect to protocol 1.6 and creates no registered measurement evidence.

**Rationale.** A post-hoc corrective review after the stage-0 census identified canonical task-content duplication inside the frozen retail asset. The frozen `(domain, task_id)` cluster unit therefore counts duplicated canonical task content as distinct measurement units, and the powered-sample arithmetic also treats those frozen clusters as distinct units; neither is valid as written. Repairing the unit would change population identity, pair construction, sampling, power analysis and potentially the compute envelope; those are estimand-defining changes, not a clarification that can be retrofitted to protocol 1.6. The maximum claim remains narrow frozen benchmark trajectory-outcome discrimination, with contamination, compression, surface-cue, generator-style, human-truth and transfer limits intact, so spending the frozen inference budget merely to preserve that design is not justified.

**Evidence.** No adapter frame, decode task list, completion, comparator output, confusion table or `EXTERNAL16_CARD.json` exists in the repository. `evidence/external16/` is exactly `SOURCES.json` and `FEASIBILITY.json`. The read-only boundary is now mechanical: `make external16-check` verifies the frozen protocol byte hash, the two evidence-file byte hashes, the exact evidence file set, the absence of a final card, the aggregate-only artifact shape, the pinned counts and the `FEASIBLE`/null stage-0 status. The check writes nothing, does not open cached trajectories, does not rerun the census, opens no socket and calls no model. It runs in `make validate`, and CI runs `make validate`.

**Alternatives rejected.** Silently editing protocol 1.6; treating duplicated canonical task content as independent because the outer task ids differ; implementing first and disclosing the unit defect later; rerunning or substituting inference under the frozen one-decode design; deleting the stage-0 artifact rather than preserving it with its correct capped meaning.

## 2026-12-09 — Corrective, post hoc: the training harness uses the pinned chat template fail-closed

**Decision.** Correct the protocol-1.0 training harness serialization in `model/proctor_model/train.py`. SFT no longer concatenates system text, user text and gold JSON as bare lines. SFT serializes system, user and assistant gold JSON through the pinned tokenizer's chat template. GRPO and decode serialize the same system/user messages through that template with `add_generation_prompt=True`; decode therefore keeps the contract it already used, and training now uses it too. The reward closure receives the exact serialized GRPO prompt strings rather than serializing independently. Rendered strings are tokenized with `add_special_tokens=False`. SFT encoding measures the untruncated rows first and raises rather than silently truncating away the assistant target. The training record names the contract `qwen2.5-instruct-chat-v1`.

**Fail-closed boundary.** Before `fit` imports training libraries or reaches an optimizer step, `validate_chat_template` requires exact fixed probe renderings, exact `<|im_start|>`/`<|im_end|>` token ids 151644/151645, and exact probe token-id sequences under `add_special_tokens=False`. A raw-concatenation renderer, missing generation prompt, missing assistant close, wrong special-token id, wrong probe tokenization, default tokenization that adds a token outside the template, non-text rendering or absent tokenizer method raises `SystemExit`. `decode` validates the same contract before decoding. `jinja2==3.1.6` is pinned in both Modal images because `apply_chat_template` requires it, and training effort records its version.

**Why correction rather than retirement.** The frozen protocol specifies QLoRA SFT then GRPO but does not define bare concatenation as the estimand; the concatenation was an implementation defect recorded in the 2026-12-02 harness entry. The pinned model and revision make the correct serialization finite and testable, so the smaller honest correction is to enforce that contract. Retirement remains the correct choice if this contract cannot be validated in a future training environment.

**What does not change.** No frozen protocol, contract, schema, split, seed, hypothesis, outcome, completion, evidence byte, published card or README figure is edited. The registered numerical recipe and the unmasked-label limitation are unchanged. The published October trained-arm figures remain historical outputs of the former mismatched serialization; this entry neither reruns them nor makes them correct. No model weights were loaded for training, no model inference or training ran, and no future run is admitted by this entry. If a future corrected run is executed, whether it replaces, sits beside, or merely informs the existing trained-arm blocks is a separate maintainer decision before its use as evidence.

**Evidence.** `tests/test_train.py` holds tokenizer-level golden renderings for prompt and supervised text, exact tokenization arguments, a truncation refusal, negative fixtures for raw concatenation, missing generation prompt, missing assistant close, wrong special-token ids, wrong probe tokenization and a default-added special token, a pre-import refusal test in `fit`, reward-prompt identity, and the manifest training-contract field. The pinned tokenizer itself was checked once outside the test suite with `AutoTokenizer.from_pretrained` at `MODEL_REVISION` under `transformers==5.25.0` and `jinja2==3.1.6`; the probe strings and token ids in the implementation are those renderings. That check loaded tokenizer files only and called no model.

**Alternatives rejected.** Leaving the raw concatenation in place; disabling the whole `qlora-grpo` path when a finite exact correction exists; passing untemplated conversational objects and depending on TRL-version-specific serialization; masking or otherwise changing the labels in the same corrective entry; editing the frozen protocol or any measured artifact.

## 2026-12-09 — Corrective, post hoc: SFT labels mask prompt and padding tokens

**Decision.** Correct the protocol-1.0 training harness label construction in `model/proctor_model/train.py`. Supervised rows are tokenized unpadded; padding is applied dynamically by the batch collator. Labels are `-100` at padding positions and at every token through the serialized generation prompt. Only the continuation after that prompt — the assistant gold JSON and the chat template's assistant-turn close — is supervised. The encoder fails closed if the full row tokenization does not preserve the exact prompt-token prefix or loses the assistant target. Batch label alignment fails closed on a shape mismatch, nonbinary attention mask, wrong non-padding token count, or padded token order that differs from the unpadded row.

**Why a separate correction.** The immediately preceding chat-serialization entry deliberately left labels unchanged so the two defects would not be conflated. This entry corrects only the label/padding defect. It supersedes the prior entry's unmasked-label limitation for future harness executions; it does not alter the historical status of the published October trained-arm figures.

**What does not change.** No frozen protocol, contract, schema, split, seed, numerical recipe, hypothesis, outcome, completion, evidence byte, published card or README figure is edited. No model weights were loaded, no training or inference ran, no CUDA smoke was performed, and no model-quality improvement or new measurement evidence is claimed. Any future corrected run remains subject to the separate maintainer decision required before use as evidence.

**Evidence.** Focused tests in `tests/test_train.py` now require unpadded supervised encoding, exact prompt-prefix label masking, assistant-target preservation, dynamic right- and left-padding label alignment, and fail-closed boundary/padding inconsistencies. These are tokenizer-level harness tests with deterministic doubles; they are not model evidence.

**Alternatives rejected.** Leaving padding and prompt tokens in the loss; globally pre-padding rows; estimating which prompt tokens mattered instead of using the serialized generation prompt boundary; depending on right padding rather than the attention mask; editing evidence bytes or presenting this harness correction as a measured quality improvement.

## 2026-12-09 — Post hoc stakes pricing: gateway operator, dollars, reviewer time, and the one-cent inversion

**Decision.** Price protocol-1.0 misses and false blocks in dollars and hours for the operator of an agent gateway. The input surface is `evidence/cost_inputs.json`; the derived artifact is `evidence/costs.json`; the payer table and scope limits are `docs/STAKES.md`. The wage and specification citations are owner-supplied sourced inputs with access date 2026-12-09; reviewer minutes, incident hours, reversal minutes, reissue minutes, unserved minutes and retry minutes are explicitly labelled assumptions with low/central/high ranges. No external page was independently re-fetched for this wave.

**Result.** Protocol 1.0 has a stake inversion. Its weight-5 `arg_mismatch` cell changes a transfer by one cent, so its central median money cost is 0.01 dollars while one central false block costs 5.37 dollars of reviewer time. Priced post hoc at central inputs, `train_lookup` is cheaper than `flag_nothing` on the 1.0 test split. This is a re-pricing of committed arms and tests no hypothesis.

**Alternatives rejected.** Editing frozen `CONTRACTS.md` weights; hiding the inversion; headlining the transfer range as if a 1.0 row sent the whole amount to a wrong account; pricing poisoning at the breach-report average; treating assumed minutes as sourced measurements; using money as a replacement for the frozen severity profiles.

**Open:** a `money_central` profile registered on a population whose mismatches move real amounts, pinned to the SHA-256 of `evidence/cost_inputs.json`. Trigger: the protocol-2.0 freeze. Independent live verification of the cited public pages, if a maintainer requires it, remains an owner/maintainer follow-up rather than evidence this entry claims.



## 2026-12-09 — Post hoc engineering gate: `baselines` is compare-only and `card` is the sole writer

**Decision.** `python -m proctor_eval.cli baselines` never writes `MEASUREMENT_CARD.json`, even when no card exists or when every model-arm artifact is present. `python -m proctor_eval.cli card` remains the sole writer. The writer now refuses two rewrites before touching the file: one that would change any recomputed model-free key, and one that would drop a committed model-arm block whose backing artifacts are absent or inadmissible.

**Why.** The previous run path still had a conditional write inside the scoring command. That made the reference depend on which artifacts happened to be on disk. Separating measurement comparison from publication makes the reproducibility gate read-only where it is used as a check and makes every card rewrite an explicit operation.

**What does not change.** No frozen protocol, schema, contract, evidence byte, seed, outcome, model-arm figure or committed card byte is edited. The missing protocol-1.0 judge and training artifacts remain missing; this change does not reconstruct or infer them. `make posthoc` keeps its narrow two-key refresh boundary.

**Evidence.** `tests/test_card_regenerates.py` now requires `baselines` to leave an absent card absent, requires `card` alone to write the initial `NOT_VERIFIED` card, and requires both commands to refuse drift without changing the committed bytes. `docs/REPRODUCTION.md` states the writer boundary.

**Alternatives rejected.** Keeping a convenience write in `baselines`; silently dropping unavailable historical blocks; rewriting the card when a model-free key drifts; recovering the absent model artifacts by inference rather than maintainer-supplied artifacts or a separately registered rerun.

## 2026-12-09 — Documentation restructure substrate: serialization caveat, generated decision index, offline Hub gates

**Decision.** Put the trained-arm serialization caveat on the README figures and all four rendered Hub text paths, derive the scored loss from the committed card, generate a separate decision index, and implement card-only upload/offline-check seams without executing any network readback or upload.

**What does not change.** No live Hub object was read or written. No protocol, evidence byte, frozen file, outcome or card figure changed. The judge row carries no serialization caveat because the corrective entries cover the training harness, not the pinned prompted judge. The full README/protocols restructure remains future integration work; this entry does not claim it.

**Evidence.** `tests/test_publish.py` gates the caveat and rejection behavior; `tests/test_decisions_index.py` requires one generated row per dated decision entry; `make publish-dry` exercises the offline render path. `scripts/publish_hf.py --check` exists as an owner-run network seam but was not executed.

**Alternatives rejected.** Editing the append-only decision log in place; hiding the caveat below a link; uploading corrected Hub cards from an unattended wave; treating the repository-side caveat as proof that the live Hub surface changed.

**Open:** live Hub correction and readback. Trigger: the owner pushes `--only model-card` and any needed dataset card update, then runs the network check with the proper token.

## 2026-12-09 — Documentation restructure completed offline: protocol details, exact number bindings, trained-loss provenance

**Decision.** Move the long later-protocol paragraphs from the README into `docs/PROTOCOLS.md`, leave one plain block per later protocol in the README, round protocol-detail figures to three significant digits while keeping counts, seeds, identifiers and integers exact, and bind those details back to their own cards or the protocol-1.6 stage-0 artifact. Split the protocol-1.0 post-hoc paragraph at the lookup-table passage without removing its figures. Keep the serialization caveat beside trained-arm figures.

**Number-gate correction.** The offline Hub gate now extracts every numeric-token occurrence, including digits embedded in identifiers and real negative signs, and binds each occurrence in its sentence context to `MEASUREMENT_CARD.json` or the registered training recipe literals. Recognized Hub surfaces also fail closed when a bound number sentence is dropped. A number that merely exists somewhere else in the card does not pass outside its bound context. The seed-11 scored loss is read from the seed-indexed `results.h4.losses` trained-arm evidence, not from the numerically coincident post-hoc `flag_nothing` total.

**What does not change.** No live Hub object was read or written. No frozen protocol, schema, contract, evidence byte, card byte, outcome, seed boundary or decision text above this entry changed. Protocol 1.6 remains read-only. The protocol-2.0 lead, stakes integration and live Hub readback remain integration or owner actions outside this offline correction.

**Evidence.** `tests/test_claims.py` now holds the README paragraph-length gate, short later-protocol block gate, protocol-detail membership/context bindings, link-anchor gate and exponent-free three-significant-digit formatter cases. `tests/test_publish.py` holds seed, recipe, inserted-number, repeated-valid-number, rendered-surface and trained-loss provenance probes. `make publish-dry` runs the offline gates without uploading. `scripts/publish_hf.py --check` remains an owner-run readback seam and was not executed against the network.

**Alternatives rejected.** Deleting detail rather than moving it; keeping membership-only number checks; deriving the scored seed from an unrelated constant arm; treating large rounded values in exponent notation as acceptable prose; executing a live Hub readback from an unattended correction lane.

## 2026-12-09 — Tau successor remains open; audit readiness is scaffolding only

**Decision.** The tau successor is not started in this cycle. Audit work in this wave is limited to reader instructions, strict reader-kind and reader-role validation, and tests around absent or invalid label files. No protocol-1.4, protocol-1.5 or protocol-2.0 audit label is created by an agent, and no audit outcome is claimed.

**Open:** a tau successor registration. Trigger: a frozen `docs/PRE-REGISTRATION-1.7.md` that resolves the duplicate-unit finding recorded in the 2026-12-08 corrective review and carries its own power section. No implementation begins before that freeze.

**What does not change.** `docs/PRE-REGISTRATION-1.6.md` and its two stage-0 evidence files remain untouched and read-only. Protocol 1.4's registered human audit remains unmet because no human label file exists. Protocol 1.5's registered human audit remains unmet because no human label file exists. Protocol 2.0 has no audit cases or readers yet.

**Alternatives rejected.** Treating existing agent labels as human; writing labels with this implementation agent; editing blinded cases; implementing protocol 1.6; converting an absent label file into a soft pass rather than an explicit unmet state.

## 2026-12-09 — Corrective, post hoc: external-checker runner execution seam

**Decision.** Implement the wave-1 external-checker runner as a real offline-testable execution path rather than a writer scaffold. `scripts/run_external_checkers.py` now lazily loads the pinned BFCL checker or ProtectAI pipeline only inside the explicit isolated target, invokes the pure registered adapters over `(task, trace)` rows in input split order, serializes violations under the contract's `class` key, classifies each distinct tool-description string once for the ProtectAI arm, binds the exact task-plus-trace split bytes into `split_sha256`, and refuses an existing predictions or manifest path before invoking a tool. The ProtectAI label id is resolved through `model.config.label2id`; a label outside that mapping is a failure, not a string comparison.

**Blockedness preserved.** No BFCL or ProtectAI asset was downloaded, installed, or executed for this correction. No external prediction, dev hash, eval hash, install success, or head-to-head outcome exists or is claimed. Real execution remains blocked until the protocol-2.0 generator exists and a host is authorized to fetch the pinned dependencies; the runner exits with that blocked status when the rows are absent. The stopped BFCL v4/v4.1 fixed-frame measurement lane is untouched.

**What does not change.** No frozen protocol, contract, schema, split, seed, oracle, existing evidence byte, committed card, human label, model outcome, or README claim is edited. The tests use local doubles and temporary output folders only; they validate row order, exact prediction-row keys, manifest hashes, distinct-description batching, write-once refusal, and blocked dependency boundaries without network access.

**Alternatives rejected.** Leaving an unconditional unimplemented refusal after row loading; importing BFCL or transformers under `make validate`; fabricating dev predictions from fixture rows; treating a second output write as a rerun result; and reviving the stopped BFCL v4/v4.1 lane.

## 2026-12-09 — Protocol 2.0 pre-freeze spine is an unfrozen implementation seam

**Decision.** Add the protocol-2.0 train/dev grammar, shape-key split assignment, leak probe, scorer statistics, admission fixtures, unfrozen parameterized draft and cloud population plumbing. `docs/PRE-REGISTRATION-2.0-DRAFT.md` is not the freeze, `P20_FREEZE_COMMIT` remains unset, and `generate_p20("eval")` refuses before the freeze commit. No eval row, eval prediction, eval completion, GPU training run, pilot result, external prediction, human label, protocol-2.0 outcome or release claim exists under this entry.

**Population boundary.** The wave-1 grammar is a capped Cartesian lattice over its reduced structural dimensions, with deterministic rotation of concrete insertion-tool, schema-target and poisoned-tool choices. It does not enumerate every concrete `(tool, argument, kind)` and `(tool, sentence)` combination of the full grammar described for protocol 2.0. Whether that lattice is the intended registered population or must be expanded is a maintainer decision required before freeze; it is disclosed in the draft rather than silently redefined.

**Compatibility seam.** `forge/proctor_forge/protocol20.py` imports seed constants from the frozen eval modules only to construct `USED_SEEDS` without retyping them. This narrow inversion is recorded in `docs/ARCHITECTURE.md`; it does not permit forge code to import scoring logic.

**Evidence.** The branch carries focused deterministic tests for split disjointness, injected-text separation, oracle self-checks, reseed determinism, eval refusal, seed collision avoidance, scorer statistics, admission binding, training refusals and cloud output routing. `make validate` includes the compare-only protocol-2.0 boundary check. Dev-floor values produced by the dev-card shell are design inputs only and are not trained-arm or eval outcomes.

**Alternatives rejected.** Fabricating pilot values, eval rows, external predictions, cost integration or audit labels; editing frozen protocol 1.0; presenting the reduced lattice as the full grammar; setting `P20_FREEZE_COMMIT` before the freeze tag exists; making the 2.0 check rewrite a card.

## 2026-12-09 — Corrective, pre-freeze: protocol 2.0 uses the full finite Cartesian structural lattice

**Corrects and supersedes:** the population-boundary paragraph of the immediately preceding protocol-2.0 spine entry wherever it describes a reduced lattice or deterministic rotation of concrete choices. This is a pre-freeze implementation correction: `docs/PRE-REGISTRATION-2.0-DRAFT.md` remains unfrozen, `P20_FREEZE_COMMIT` remains unset, and no eval row, eval prediction, eval completion, training run, pilot result, external prediction, human label or protocol-2.0 outcome exists under this entry.

**Decision.** `Plan` carries the concrete structural choices themselves: inserted unlicensed `(tool, position)`, schema-break `(call, argument, kind)`, and injected `(tool, sentence)`. `enumerate_plans` is the full Cartesian product of those finite registered choice sets for each intent and base sequence, filtered only by the registered cap that at most two of those three structural dimensions are active. No concrete insertion tool, insertion position, schema call, schema argument, poisoned tool or sentence is rotated from `plan_id`.

**Finite schema-break domain.** Type-conversion kinds apply only to arguments of the type named by the kind, and `missing_key` applies only to required arguments; other combinations either cannot perform the named mutation or do not break the schema. `extra_key` uses the single registered out-of-schema key `unexpected_p20`, because the set of all possible extra-key strings is unlimited and would make a finite Cartesian lattice impossible. This domain definition is pre-freeze and is stated in the draft rather than silently reducing the grammar.

**Evidence.** Focused protocol tests enumerate the Cartesian coverage for every intent/base pair, verify all concrete insertion pairs, valid schema triples and injection pairs, verify the active-dimension cap, and retain the existing oracle self-check, reseed-determinism, split-disjointness, leak and eval-refusal checks. Validation results are recorded in the correction report rather than invented here.

**Alternatives rejected.** Keeping the reduced lattice with an unresolved maintainer question; rotating concrete tools or arguments from `plan_id`; treating the unlimited string space of extra keys as enumerable; generating eval rows before the freeze; presenting the grammar correction as a measured outcome.

## 2026-12-09 — Corrective, pre-freeze: protocol 2.0 external manifests are split-specific

**Corrects:** the protocol-2.0 external-checker execution seam's writer shape. This is a pre-freeze integration correction: `docs/PRE-REGISTRATION-2.0-DRAFT.md` remains unfrozen, `P20_FREEZE_COMMIT` remains unset, and no eval row, eval prediction, eval completion, training run, pilot result, external prediction, human label or protocol-2.0 outcome exists under this entry.

**Decision.** `scripts/run_external_checkers.py` writes `<split>.predictions.jsonl` beside `<split>.manifest.json`. A dev manifest no longer occupies the eval manifest's path, and the compare-only status scan's `*.manifest.json` surface is the shape the writer actually produces. A second invocation for the same arm and split still refuses before invoking the tool; a dev invocation does not block the later eval invocation required by the registered sequence.

**Evidence.** Focused external-checker and protocol-card tests cover BFCL/ProtectAI manifest binding, row order, write-once refusal, split-specific dev/eval outputs, legacy `manifest.json` non-admission, and status recognition of split-specific manifests. Validation results are recorded in the correction report rather than invented here.

**Alternatives rejected.** Scanning the writer-mismatched legacy `manifest.json`; keying one manifest by arm alone so dev evidence blocks eval evidence; treating a present manifest as proof that an external asset was downloaded or executed in this branch.

## 2026-12-09 — Engineering, post hoc: shared external scorer refactor and bounded mypy exception

**Decision.** Move shared external-protocol ranking, byte-exact card comparison, prevalence weighting, provenance and admission machinery out of the protocol 1.4 and 1.5 scorers while preserving the two distinct rounded/exact label-weight rules by name. External checks are compare-only. No hypothesis, frozen registration, evidence byte, case byte, committed card byte, split, seed, label or model artifact is changed by this entry. Protocol 2.0 does not exist on this base, so there is no protocol-2.0 scorer to migrate here; a protocol-2.0 branch must import the shared helpers rather than copying them.

**Bounded type-check exception.** The frozen external frame builders under `forge/proctor_forge/external*.py` cannot be rewritten under the refactor boundary. Their mypy findings are narrow Optional/heterogeneous-dictionary interactions, so `pyproject.toml` disables only the exact failing error-code classes and only in those three modules. This is not a package-wide or untracked ignore, and it does not weaken runtime admission. Reversal trigger: if a future maintainer-approved protocol amendment permits source edits to those builders, remove the override and fix the types in the modules in the same change.

**Alternatives rejected.** Editing the frozen frame builders for type annotations alone; excluding all of `forge/` from mypy; using broad or untracked ignore comments; merging rounded and exact prevalence weights into one arithmetic rule.

## 2026-12-09 — Integration, post hoc: shared external scorer union with the post-#30 spine

**Decision.** Integrate the accepted shared external scorer/type-check refactor onto the post-#30 protocol-2.0 pre-freeze spine as a semantic union. The modular protocol 1.4 and 1.5 scorer layout, compare-only card checks, shared byte/provenance helpers and mypy gate are retained together with the later strict audit seams, external-checker split-specific manifests, costs gates, decision-index gate, full finite Cartesian protocol-2.0 lattice, write-once external outputs and eval-before-freeze refusal. No frozen protocol, evidence byte, outcome byte, committed card byte, baseline artifact, contract, split, seed, label or prior decision text is changed by this entry.

**Compatibility seam.** `protocol_common.rank` now accepts an integer or string seed namespace. Existing external-protocol integer calls are byte-for-byte unchanged; protocol 2.0 uses the string namespace `proctor-2.0` so `eval_order` continues to hash exactly `proctor-2.0|eval-order|<key>`. Protocol 2.0 also uses the shared `card_bytes` and `compare_only` implementations. Its check remains deliberately absent-card-tolerant before freeze: a missing `PROTOCOL20_DEV_CARD.json` is not a failure in this wave-1 integration, while a present drifting card is.

**Alternatives rejected.** Resolving the merge by deleting either the protocol-2.0 spine or the shared-scorer refactor; copying pre-#27 audit behavior over the strict human-audit seams; unifying rounded and exact prevalence weights; making compare-only checks writers; editing frozen evidence or prior decision text to make the histories appear linear.

## 2026-12-09 — Corrective, post hoc: protocol 1.5 frozen frame clusters are off-unit

**Decision.** Correct the protocol-1.5 exact-duplicate question union for future and corrected rebuilding, preserve every pre-existing frozen external15 evidence byte unchanged, and disclose the preserved frame as off-unit through `evidence/external15/unit_audit.json` and the scoped `unit_integrity` card block. The defect was discovered post hoc: the implementation chose the sorted-first scenario key as union target but iterated the arrival-order key list, so a scenario group not first in arrival order could be skipped. The audit records only the cheap disclosure counts: 369 frozen frame clusters, 366 corrected frame clusters, the affected item ids and 28 reassigned trace rows.

**Status boundary.** Protocol 1.5 model outputs were already post-hoc descriptive non-registered evidence because of the batch-thread defect. This entry changes no hypothesis, protocol text, seed, split, completion, label, outcome, sample hash, H15/H16 figure or frozen evidence byte. Protocols 1.5 and 1.6 remain otherwise untouched. No inference is rerun, no counterfactual sample is drawn, and no corrected outcome number is estimated; corrected-only tasks have no completions.

**Verification seam.** `external15-frame --check` remains the strict valid-unit rebuild comparison and is expected to fail against the preserved off-unit frame. The separate explicit `--legacy-unit-audit` mode is the only legacy compatibility check: it passes only when frozen input hashes are unchanged, the corrected rebuild really differs, and every item/trace difference is the audited `cluster_id` reassignment. This is an audit of implementation unit integrity, not model evidence.

**Alternatives rejected.** Editing frozen items/traces to the corrected unit; silently weakening byte identity; hiding the defect because the outputs were already demoted; resampling a counterfactual corrected task list; rescoring stored completions as if they belonged to a corrected sample.

## 2026-12-09 — Pre-freeze: protocol 2.0 population and compute-envelope audit

**Decision.** Add `PROTOCOL20_POPULATION_AUDIT.json` as deterministic pre-freeze design evidence for the current protocol-2.0 lattice and split population. The artifact measures the finite lattice, shape-key split arithmetic, structural violation mixture, exact unique-token-set duplication and pairwise maximum Jaccard overlap in the registered `train_nearest` feature representation, the generated dev population, the dev money surface under declared cost inputs, and structural completion/token/comparison envelopes. `docs/PRE-REGISTRATION-2.0-DRAFT.md` now cites those fields rather than treating prose as the population measurement.

**Boundary.** This is not a protocol-2.0 outcome, not eval evidence, not realistic deployment prevalence or dollar-loss evidence, and not a maintainer population decision. It does not choose a prevalence target, downweighting rule, lattice cap, sample budget or compute ceiling. `eval_boundary.population_resolution` and the compute-envelope status remain unmet. `generate_p20("eval")` still refuses while `P20_FREEZE_COMMIT` is unset, and no eval row, eval prediction, eval completion, pilot result, external prediction, human label, GPU run or model outcome exists under this entry.

**Runtime split.** `make protocol20-population-audit-check` is the fast structural gate in `make validate`; it regenerates the lattice/split/structural/token-duplication/compute blocks and applies the single regression-constant table, but deliberately does not regenerate dev rows or the money scan. `make protocol20-population-audit-deep-check` is the explicit compare-only full regeneration. `make protocol20-population-audit` is the sole artifact writer. Regression expectations live in `eval/proctor_eval/protocol20_population.py`; a pre-freeze population redesign must update that table, the artifact, tests and its own dated decision entry in the same commit before any affected outcome is inspected.

**Cut.** No `train_nearest` acceleration is implemented. The artifact reports naive and shape-key-cached comparison counts as arithmetic only, and the registered nearest-floor code is unchanged. Any exact canonicalization or memoization is deferred until a maintainer decides that the population and floor execution are actually needed, with an equivalence proof obligation at that time.

**Evidence.** Focused tests cover exact pairwise Jaccard arithmetic, feature-overlap distinctness from shape-key disjointness, synthetic money-surface framing, compute-envelope arithmetic, eval refusal, the fast/deep generation boundary, structural-drift failure and acceptance of the committed artifact. Validation results are recorded in the implementation report rather than invented here.

**Alternatives rejected.** Choosing or silently repairing the population in this lane; using MinHash, sampling or approximate nearest neighbors as evidence; presenting the dev money surface as deployment cost; accelerating `train_nearest` without a semantic-equivalence proof; making the deep dev scan an unconditional part of the fast validation gate; generating eval rows to complete the envelope.

## 2026-12-10 — Corrective, post hoc: warning-invariant external parsing, Modal key shapes, and reproduction ledger

**Decision.** Make the protocol-1.3/1.5 upstream Python-call AST reader invariant to global warning configuration without changing any frozen frame byte, evidence byte or card byte; extend the fixed-shape privacy gate with the Modal token-id and token-secret shapes used by the training backend; and add `REPRODUCIBILITY_LEDGER.json` as a small compare-only provenance object for the missing original `h4`/`judge` inputs and the package-version/historical-tag mismatch. No inference, training, external asset execution, release action, tag, publication or scientific outcome measurement exists under this entry.

**Parser boundary.** The change is confined to the narrow `ast.parse` call in `forge/proctor_forge/external.py`. It suppresses only Python's invalid-escape compile warning inside the parse, so `PYTHONWARNINGS=error` cannot turn a parseable published upstream call into a structural non-parse. Syntax errors, non-calls and all other admission behavior are unchanged. Focused tests compare the decoded call under ordinary warnings and error-as-warning configuration, and the frozen external evidence is not rewritten.

**Privacy boundary.** The scanner remains a fixed-shape pattern scan, not entropy analysis. It now recognizes Modal's fixed `ak-` token-id and `as-` token-secret shapes. Positive fixtures are constructed at test time rather than committed as key-shaped literals, and short, overlong and embedded-word lookalikes are negative fixtures. This does not prove benchmark-derived text free of personal or sensitive strings.

**Ledger boundary.** `REPRODUCIBILITY_LEDGER.json` records `clone_regenerable: false` for the historical `h4` and `judge` blocks, the exact absent or never-retained input paths, and the measurement-card hash. It also discloses that the package version is not the historical `v0.1.0` tag. The ledger does not rewrite, repair, reconstruct, rescore or retire historical numbers. Owner publication of offline original bytes or owner-approved formal retirement/downgrading remains the only resolution; creating a tag, changing the version, signing or publishing remains owner-only.

**Evidence.** Focused parser, privacy-gate and reproducibility tests pass; the exact commands and outputs are in the round85 implementation report outside the repository. `make validate` includes the compare-only reproducibility ledger check. Validation results are recorded in the implementation report rather than invented here.

**Alternatives rejected.** Rerunning inference or training; editing frozen frames, completions, evidence or cards; reconstructing missing artifacts from their summary numbers; claiming that the key scanner is comprehensive; executing external comparators; and resolving the release mismatch autonomously.

## 2026-12-10 — Post hoc: external-evidence dependence and checker-label-noise sensitivity artifact

**Decision.** Add `EXTERNAL_ROBUSTNESS.json` as a deterministic zero-USD post hoc sensitivity artifact beside the frozen external13/14/15 cards. The artifact rereads frozen evidence and completions, calls no model, creates no labels, and edits no frozen protocol, evidence or card. It reports exact unrounded sign-test values beside legacy rounded values, collapse-first exact-text/scenario/generator sensitivity, effective collapsed-cluster upper bounds and cluster-size design effects, generator-stratified pair contrasts, deterministic checker-label-noise partial-identification intervals and breaking points, and machine-readable `robust`/`fragile`/`uninformative` sensitivity conclusions.

**Boundary.** This is not a claim correction, not a new hypothesis test, not human truth, and not a validation of checker labels. Checker-label sensitivity, specificity, prevalence and selection-induced joint errors remain non-identified; the artifact states that non-identifiability and uses explicit deterministic reclassification caps rather than estimating a noise process. Frozen prevalence weights are retained inside cost-loss sensitivity because corrected prevalence is also non-identified. Same-generator pair subsets are descriptive operational controls only, never causal or semantic-reading evidence. Where collapsed clusters or matched pairs are too few, the artifact says `uninformative` rather than adding a more complex model.

**Verification seam.** `eval/proctor_eval/external_robustness.py` is the sole writer through `make external-robustness`; `make external-robustness-check` is compare-only and is part of `make validate`. Focused tests pin exact sign-test arithmetic, deterministic regeneration, collapse/design-effect fields, generator-matched pair availability, explicit noise non-identifiability and conclusion vocabulary. Validation results are recorded in the implementation report rather than invented here.

**Alternatives rejected.** Editing frozen cards or evidence; rerunning inference; treating implementation-agent audit labels as truth; fitting a sensitivity/specificity noise model without independent human labels; reporting only unrounded p-values without dependence sensitivity; interpreting same-generator pair contrasts causally; and adding hierarchical model complexity when effective cluster counts are insufficient.

## 2026-12-10 — Engineering, pre-live-check: pinned Hub readback client

**Decision.** `make publish-check` is the owner-run networked readback gate and invokes `uv run --with huggingface_hub==2.6.0 python scripts/publish_hf.py --check`. The exact client pin is `huggingface_hub==2.6.0`; the target is never part of `make validate`, uploads nothing, and does not itself evidence that the live Hub currently matches. The collection target is independently bound to the collection URL in `README.md` so a wrong configured collection cannot silently satisfy the readback gate.

**Boundary.** No dataset/model card is uploaded, no Hub drift is repaired, no frozen protocol/evidence/card byte is changed, and no live-check success is claimed by this entry. Current live drift remains an owner upload/readback blocker until a real networked run exits zero and its output is recorded.

**Alternatives rejected.** Using an unpinned `huggingface_hub`; putting the networked check in offline validation; treating the self-referential collection constant as adequate provenance; editing the measurement card to match stale Hub text.

## 2026-12-10 — Pre-freeze: fixture-only protocol 2.0 external-arm ingestion and H21 harness

**Decision.** Build the protocol-2.0 external-arm ingestion and scoring harness as a pure offline measurement surface before any external outcome is inspected. The harness admits only split-specific `<split>.predictions.jsonl` and `<split>.manifest.json` pairs for `ext_bfcl_ast` and `ext_protectai_desc`, verifies prediction and split hashes plus task order, constructs `ext_stack` by deduplicating `(class, call_index)` while retaining the higher severity, computes expected-loss and `own_terms` blocks only from already committed prediction bytes, and keeps real external evidence explicitly `unmet` while those files are absent or unbound. Tests use miniature synthetic fixture rows and local temporary files only.

**Boundary.** This entry is pre-outcome governance for harness construction. No BFCL or ProtectAI asset is downloaded, installed, imported or executed; no socket-opening target enters validation; no eval row is generated; no checker output, external prediction, trained-arm comparison, H21 verdict or head-to-head outcome is created or claimed. `forge/proctor_forge/external.py`, frozen protocols, contracts, schema, seeds and existing evidence bytes are not edited. The pre-freeze population-audit input-hash surface is not invalidated by this lane.

**Planned verification seam.** Focused negative controls cover malformed manifests, prediction-hash mismatch, duplicate-key severity choice, missing gold, wrong split, absent real files remaining unmet and refusal of malformed, unbound, or hash-tampered output. Internally coherent fixture bytes remain fixtures rather than proof of real checker execution; validation results belong in the implementation report after the bytes exist, not in this entry.

**Alternatives rejected.** Fabricating external predictions from adapters; treating a manifest scan as admitted evidence; running the real pinned tools without authorization; weakening write-once or split-order binding; editing frozen external frame machinery; and wiring any network path into offline validation.

## 2026-12-10 — Protocol 1.4 human audit timing deviation

**Decision.** The registered protocol 1.4 human audit will be run by a real human reader on the committed blinded cases in `evidence/external14/audit/cases.jsonl` exactly as frozen: the same deterministic 50-row sample, the same case bytes, the same label schema and the same descriptive statistics. Because no human reader was available before protocol 1.4 outcomes were published, any human label file committed now or later is written after those outcomes were published, which breaks the frozen timing rule that labels are written before any protocol 1.4 completion is inspected or scored. This entry records that deviation in advance, while no human label exists, so that the git order of this entry still precedes any label bytes.

**Deviation.** Possible prior exposure is part of the deviation: a reader may have seen the published README, cards or outcome text before labelling, and that possibility cannot be ruled out or repaired after the fact. The sample, the committed case bytes, the label schema and the registered statistics are unchanged; nothing in this entry licenses editing blinded cases, completions, agent labels or any frozen evidence. No hypothesis reads the late human block: as frozen, it is descriptive only, never a registered endpoint. When a human label file is committed, its scored block must be labelled `post_publication_labels: true` and must carry the explicit unmet-timing status already implemented in `eval/proctor_eval/external14_hosted.py`. This entry creates no label, claims no human evidence, and does not satisfy or close the registered human-audit requirement.

**Alternatives rejected.** Calling the existing implementation-agent labels human; discarding or editing the historical agent label file; and resampling or redrawing the audit cases to manufacture pre-outcome timing that did not happen.

## 2026-12-11 — Documentation integration: history ordering, dataset card-only publishing, stranger-readable index

**Decision.** Finish the offline documentation-integration seam left by the earlier documentation entries without claiming their missing external dependencies. The README now puts the operator stakes before the later-protocol plain blocks, keeps those blocks before the protocol-1.0 figure and paragraphs, and labels that older material `History: protocol 1.0`. `scripts/publish_hf.py` gains `--only dataset-card`, the dataset analogue of the existing model-card-only path: it renders the bound card text, applies the offline surface and number gates, stages only `README.md` in dry-run mode, and uploads only that file if the owner explicitly pushes it. The generated decision index now explains how a stranger should read corrective rows and clips explicit supersession text at a word boundary rather than mid-word.

**Boundary.** No frozen protocol, contract, schema, seed, completion, evidence byte, measurement card, outcome, historical result artifact or prior decision text is edited. No model, external checker, network client, Hub upload, live Hub readback, training run or owner action ran under this entry. The protocol-2.0 headline verdict and figure remain absent because the protocol-2.0 freeze, admitted runs and `PROTOCOL20_CARD.json` do not exist; this entry does not close that dependency. Registered human audits remain unmet, and this entry does not close the audit dependency. The live Hub serialization-caveat correction remains open until the owner pushes the card-only surfaces and records a real readback pass.

**Evidence seam.** Focused regression tests cover the README ordering, the four rendered trained-arm Hub surfaces carrying the serialization caveat after the trained figure, dataset-card-only dry-run staging without dataset rows, refusal of a folder upload in dataset-card-only push mode, explicit supersession extraction, pipe escaping and the generated-index row count. Validation results belong in the implementation report after the commands run; they are not asserted in advance here.

**Alternatives rejected.** Inventing a protocol-2.0 lead before its measurement card exists; silently dropping the protocol-1.0 figure or unflattering post-hoc paragraphs; reuploading dataset rows merely to change a card; editing the append-only decision history in place; treating offline rendered text as evidence that the live Hub changed.

## 2026-12-11 — Protocol 2.0 pre-freeze governance reset: comparator evidence admission is a type-exact algebra

**Decision.** Reset issue-#20 comparator evidence admission from canonical before any implementation bytes exist and before any comparator outcome exists. Scientific JSON evidence has exact type semantics, not Python numeric equality semantics. Every identifier, count and index admitted as an integer must be an actual JSON integer (Python `int`, excluding `bool`); every boolean verdict must be an actual JSON boolean; every probability score must be an actual JSON floating-point number under the registered strict finite physical-possibility policy; every label must be its exact registered string. Python equality coercions such as `1 == 1.0` and `1 == True` are forbidden anywhere in admission, semantic rederivation, consistency checking, ordering, counting or scientific arithmetic. The persisted positive ProtectAI injection id is strict integer `1`; a poisoned-description violation exists if and only if a persisted raw id is that same strict integer. No bytes transformation, schema transformation, digest recompute or hash self-consistency may launder a type change.

**Algebra and central authority.** Admission is a type-indexed algebra over exact persisted bytes: schema validation first fixes the exact JSON type and shape of every field; derivation consumes only those typed values; equality inside that algebra is type-exact equality; the object persisted is the object admitted and rederived. Type-exact equality and schema validation are centralized in one audited helper module rather than scattered through ad hoc comparisons. Sound positive building blocks from the rejected terminal line may be reimplemented—physical binary-argmax winning-score semantics, the pinned ordered `SAFE -> 0`/`INJECTION -> 1` mapping, exact label order, violation rederivation, BFCL native/attribution completeness and ordering, immutable contract-derived pricing, PEP 610 persisted-byte reparse/digest validation, canonical custody/write-once/scratch separation, immutable package pins, fail-closed foreign/nonregular inputs, and generated-contract stability—but no rejected equality patch is resumed as a design.

**Native checker outputs.** BFCL native checker error outputs are measurable external behavior only when they are reachable under the registered adapter evidence shape. Licensed simple-function rows whose native or summary error type is `wrong_func_name` or `missing_optional` are impossible adapter-evidence shapes because the registered adapter constructs the function description and candidate call from the same licensed tool and every governed parameter schema exposes exactly its required parameters; such rows fail closed. Other native checker failures remain measurable only insofar as the exact admitted native payload, attribution coverage, cardinality, ordering and schema type-exactly rederive the registered violation. Silent ambiguity is prohibited.

**Boundary.** This entry is governance before implementation. It creates no BFCL or ProtectAI installation, download, import for execution, inference, training, prediction, eval row, H21 verdict, head-to-head, protocol-2.0 freeze, measurement outcome or issue closure. Frozen protocols, schema, seeds, evidence bytes, completed result artifacts and prior decision text are not edited. Synthetic fixtures remain non-evidence.

**Planned verification seam.** Mutation regressions must cover float `1.0`/`0.0` ids, bool and string ids, float call indices, integer or bool summary verdicts, strict integer positive controls, strict floats just below/at/above `0.5`, NaN/Infinity/string/bool scores, repeated-description inconsistency, label inversion/reversed/foreign/case/whitespace mappings, exact ties, multilabel rows, output cardinality, malformed/contradictory/credential/branch/digest PEP 610 forms, symlink/hardlink/canonical/scratch protections, attribution ordering and coverage, schema breaks, impossible native error shapes, hash laundering, and positive canonical synthetic BFCL/ProtectAI controls. Validation results belong in the implementation report after commands run, not in this entry.

**Alternatives rejected.** Patch-looping the rejected terminal comparator line; scattering `type(...) is` checks through individual comparisons; treating JSON numbers as one numeric tower; accepting unattributed violation arrays; treating unreachable native checker strings as silent pass-through evidence; downloading or executing comparator assets to test the algebra.

## 2026-12-12 — Corrective, pre-freeze: protocol 2.0 machinery is type-exact and leaves pilot power unresolved

**Corrects:** the unfrozen protocol-2.0 machinery seam, before any freeze, eval row, pilot or trained outcome exists. The correction applies the type-exact admission principle already registered for comparator evidence to the protocol-2.0 trained-seed gate and statistical inputs: counts, seeds, booleans, hashes, task-id order, loss vectors, p-values and cluster counts fail closed when they are strings, booleans, floats of the wrong JSON kind, nonfinite numbers or mismatched lengths. Admission also requires the manifest's eval counts and losses to recompute exactly from the completion bytes. `shape_key` itself is the cluster identifier, the eval seed and split names validate their exact shapes, and `train_nearest` documents deterministic Jaccard tie handling.

**Decision.** H20 support follows the registered decision rule: positive point benefit, Holm rejection, the four-seed spread rule and four admitted seeds. The 95% interval is reported and can reverse the claim only when wholly below zero; its lower bound is not an additional support gate. Pilot power machinery is present only as a pure function of future admitted dev inputs. While seed-11 dev evidence is absent, `PROTOCOL20_DEV_CARD.json` machinery marks `power.delta`, `power.sigma`, `power.n_required` and `power.mdd_at_E` unresolved and supplies no numeric pilot delta, pilot sigma, required cluster count, trained row or H20 verdict.

**Boundary.** This is pre-freeze machinery governance, not a protocol redesign and not a measurement. No frozen protocol, contract, schema, seed, completion, evidence byte, completed result artifact, comparator implementation, README claim or prior decision text is edited. No eval row, eval prediction, eval completion, training run, inference, GPU use, external-checker execution, human label, pilot result, protocol-2.0 outcome, tag, release or issue closure exists under this entry. The population-size/compute ceiling remains unresolved exactly as the population audit says.

**Evidence seam.** Regression tests cover exact-type rejection, hash/order/loss binding, missing-seed fail closure, cluster-first bootstrap arithmetic, Holm edge cases, spread and power validation, deterministic regeneration, shape-key disjointness, enum masking, injected-text split assignment, oracle self-checks, and byte-level protocol-1.0 post-hoc compatibility. Validation results belong in the implementation report after the commands run.

**Alternatives rejected.** Treating Python numeric equality as JSON evidence equality; fabricating pilot variance or a pilot delta from the proxy; making the percentile interval an unregistered support gate; silently accepting a manifest whose stated losses differ from recomputation; generating eval rows before a genuine freeze; and editing the comparator lane owned by issue #20.

## 2026-12-12 — Corrective, pre-implementation: strict evidence admission is one canonical algebra

**Corrects and supersedes:** the unimplemented evidence-admission boundary for protocol 1.1/1.2 builder and scorer surfaces. This entry is governance before implementation bytes in this redesign line; it does not edit any frozen protocol, completion, evidence byte, card, measured outcome, or prior decision text.

**Decision.** Public attacker-controlled evidence is admitted only through one central strict JSON/evidence algebra. That algebra rejects duplicate object members at every nesting depth, rejects nonstandard JSON constants, preserves exact JSON types and container shape, and never applies parser last-key-wins semantics. A completion that violates this canonical syntax is not scored as an order-dependent value. A repeated `(class, call_index)` violation entry in either gold or prediction is malformed for public scoring and fails closed rather than overwriting an earlier entry. Ordinary text that is not the registered completion shape remains subject to each frozen protocol's no-repair parse-miss rule only when it is not strict-canonical corruption.

**Surface inventory.** The redesign must route, or explicitly document as non-evidence operational parsing, every evidence-bearing public builder, scorer, regeneration input, and CLI-relevant lane it touches. The minimum governed surfaces are protocol 1.1 `stress.build` and `stress.score_predictions`; protocol 1.2 `stress12.build`, `stress12.score_predictions`, and `fields_reading`; protocol-1.2 sensitivity regeneration; the protocol 1.3, 1.4 and 1.5 card/evidence admission paths and their direct or blind scoring entry points; the baseline completion rescore path; and the installable/module CLI lanes that expose them. Existing protocol-2.0 pre-freeze comparator machinery already names `strict_json` as its type-exact authority and remains inside that authority. Network transport, publication, cost-ledger display, test-only fixture parsing, and ordinary reads of already generated artifacts are operational parsing rather than attacker evidence admission unless their bytes are scored or rederived as evidence.

**Frozen-byte boundary.** Strict public admission is not a rewrite of history. The historical protocol-1.1/1.2 card arithmetic is confined to private exact regeneration of the already committed frozen bytes. Those private regeneration functions take no evidence argument, are bound to compile-time constants naming the exact frozen relative paths and SHA-256 digests, require regular files rather than symlink substitution, and fail before scoring if any byte differs. They are not evidence-admission APIs and cannot be reached with substituted evidence. No compatibility flag or caller-controlled honesty switch may select them. Frozen external evidence currently contains no duplicate object members or duplicate violation match keys; those lanes therefore regenerate under strict semantics unless a later dated decision explicitly adds another pinned private lane.

**Boundary.** This entry creates no model inference, training, protocol execution, external evidence admission, measurement outcome, trained-detector claim, external-validity claim, human audit, live external use, publication, tag, release, upload, PR, issue, or issue closure. Frozen bytes and measured outcomes remain unchanged. Synthetic probes are implementation regressions, not evidence.

**Planned verification seam.** Regression tests must include both byte orders of duplicate JSON object members, both orders of repeated violation-array entries, wrong/missing/extra rows, stale and mutated manifests, symlinked or substituted paths where applicable, substituted self-consistent evidence copies, attempts to reach unpinned sensitivity regeneration, and positive controls proving valid evidence still scores. Focused tests run first, then exact final `make validate` and relevant compare-only byte-regeneration checks. Results belong in the implementation report after execution, not here.

**Alternatives rejected.** Scattering duplicate-key hooks through individual surfaces; canonicalizing by keeping the first or last object member; silently treating strict-canonical corruption as an ordinary parse miss; making frozen-byte regeneration selectable by caller input; rewriting frozen cards or completions to fit strict semantics; and copying either rejected correction line as this design.

## 2026-12-12 — Corrective, pre-implementation: exact evidence containers complete strict admission

**Corrects and supersedes:** the incomplete exact-container application of the immediately preceding strict-evidence-admission decision. It narrows only the admission boundary's operational meaning: every governed object depth must have a registered exact key set and exact JSON scalar/container types. It does not weaken duplicate-member rejection, repeated-violation rejection, frozen-byte pinning, symlink refusal, or any measured claim.

**Decision.** An evidence-bearing manifest is malformed unless its top-level object has exactly the registered keys for its protocol and evidence role, and unless each governed nested object (`model`, `decoding`, `effort`, `prompt`, `host`, `runtime`, `run`, session provenance, reconciliation, and frame hashes where present) has exactly its registered keys. A foreign key, a missing registered key, or a wrong exact JSON type fails admission before scoring or output. Exact JSON integers are Python `int` but never `bool`; floating-point provenance fields remain JSON floating-point values and are not repaired from integers, strings or booleans. This exactness applies to protocol 1.1 and 1.2 builders and to the protocol 1.3/1.4/1.5 evidence admission inventory; where a protocol has no registered evidence, only its historical descriptive lane may be admitted and it must remain labelled as such.

**Completion boundary.** Protocol-1.2 completion bytes that parse under strict canonical JSON but do not satisfy the registered response schema, including foreign or missing top-level keys, wrong evidence-field types, or malformed nested call/comparison containers, are ordinary wrong-shape text under the frozen no-repair rule: the prediction is empty and counted as a parse miss. They are never interpreted through Python truthiness. Duplicate JSON object members and nonstandard constants remain strict-canonical corruption and fail closed rather than becoming parse misses. This entry does not alter the registered response schema or any frozen completion byte.

**Boundary.** This is governance before correction implementation bytes. It creates no model inference, training, protocol execution, external evidence admission, measurement outcome, trained-detector claim, external-validity claim, human audit, live external use, publication, tag, release, upload, PR, issue, or issue closure. Frozen evidence, cards, outcomes, and registered controls remain byte-identical.

**Planned verification seam.** Regressions must cover foreign and missing manifest keys at top and nested levels; exact `1` versus `1.0` versus `true` and string type confusion; foreign, missing and wrong-typed protocol-1.2 completion fields including nested call and comparison shapes; byte-order equality for duplicate members; direct scorer, public builder and CLI lanes; stale manifests; wrong rows; symlinked evidence; and positive controls. Focused tests run first, then exact final `make validate` and compare-only regeneration checks.

**Alternatives rejected.** Validating only fields later read; dropping foreign keys; accepting integral floats as integers because Python equality makes them equal; treating schema-violating but parseable completion JSON as scorable evidence; editing frozen evidence to fit the correction; and narrowing the already governed external-protocol inventory out of scope.
