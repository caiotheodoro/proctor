# Pre-registration 1.3: calls other models made, labelled by someone else's checker

Revision: `1.3.0`

Frozen. The commit that adds this file touches only this file and `docs/DECISIONS.md`. After it, this file is not edited; a change is a dated entry in `docs/DECISIONS.md`.

Protocols `1.0.0` (`docs/PRE-REGISTRATION.md`), `1.1.0` (`docs/PRE-REGISTRATION-1.1.md`) and `1.2.0` (`docs/PRE-REGISTRATION-1.2.md`) are not amended, replaced, or reinterpreted. Their cards stay as written. This is a fourth, later protocol. With respect to the earlier three every figure it produces is post hoc, and every table that quotes one says so. Its card is `EXTERNAL13_CARD.json`.

## Why a fourth protocol

Protocol 1.2 ended on an **Open:** whether a model arm beats the cheap arms on a population a rule program does not solve, with the trigger "traces that were not rendered by this repository's generator". Every earlier population was written by this repository, and on every one a short program scored 0 or close to it. The question "is a reading model worth its cost" was never asked where rules are wrong.

This protocol asks it on rows this repository did not write and did not label.

## What was known when this froze

Stated so a reader can discount it.

- The frame builder, the cheap arms, the prompt, the analysis, the decode script, the workflow and their tests are in commits before this one. So is the development split, `evidence/external13/dev/`. **The evaluation split has not been built.** No code path has been run with `--split eval`, no file under `evidence/external13/eval/` exists in any commit, and the count of eligible evaluation questions is not known to the author. `SOURCES.json` hashes whole source files, which contain evaluation rows; the files were downloaded and hashed, and only rows whose id falls in `dev` were decoded or printed. The split rule is a pure function, so this part is self-attested; the decode's place after this file is not (see below).
- Development frame: 202 questions, 1357 calls from 7 generators: 1216 clean, 99 `arg_mismatch`, 29 `schema_break`, 13 `wrong_tool`. Dropped: 243 results that are not a list of calls (all of one generator, `tiiuae_Falcon3-3B-Instruct-FC`, whose published results are text; it stays registered and contributes no development row), 12 with a call count other than one, 5 whose decode differs, 7 with an email-shaped string.
- **Every cheap arm is wrong on the development frame.** Rows wrong of 1357, then audit and enforce means: `dev_frame_lookup` 110, 0.78, 0.16; `schema_only` 120, 0.86, 0.18; `flag_nothing` 141, 0.93, 0.19; `dev_sample_lookup` 294, 0.81, 1.83; `rules_overlap` 395, 0.89, 2.66; `rules_literal` 404, 0.97, 2.70; `flag_everything` 1357, 4.81, 24.07. `schema_only` finds 21 of 29 `schema_break` and 0 of 99 `arg_mismatch`. `rules_literal` finds 55 of 99 `arg_mismatch` and flags 340 of 1216 clean calls. `dev_frame_lookup` is fit on these rows, so its figures here are in-sample.
- Development matched sample at seed 1301: 75 questions, 150 tasks. Rows wrong of 150, then audit and enforce means: `dev_sample_lookup` 48, 2.26, 1.70 (in-sample); `rules_overlap` 51, 2.05, 2.23; `dev_frame_lookup` 50, 3.27, 0.69; `rules_literal` 59, 2.64, 2.64; `schema_only` 59, 3.88, 0.84; `flag_nothing` 75, 4.40, 0.88; `flag_everything` 150, 4.12, 20.60.
- **Prompt development, and it was not encouraging.** Two layouts of the user message were tried, on development questions only. The first put the request, tools and call in one JSON object; the 7B file decoded 11 tasks under it on the campaign VM (audit total 31, enforce 11; 2 of 5 `arg_mismatch` found, 1 of 5 clean calls flagged) and the Phi file 1. It was replaced by the frozen layout, request then tools then call, so that the two calls of a pair share a prefix; the instruction text also gained one sentence about restated values. That is the one prompt revision, and the first layout's completions are not in the tree.
- Under the frozen prompt, on a hosted runner (run 47243043005, commit `5f9eaa1`), the first 12 development questions, 24 tasks:

  | arm | audit total | enforce total | rows wrong | failed call only flagged | passed call only flagged |
  |---|---|---|---|---|---|
  | `ext_qwen7b_q4` | 86 | 46 | 11 | 5 | 2 |
  | `ext_phi4mini_q4` | 109 | 41 | 13 | 2 | 2 |
  | `dev_sample_lookup` (in-sample) | 52 | 68 | 10 | | |
  | `rules_overlap` | 54 | 78 | 11 | | |
  | `rules_literal` | 65 | 85 | 12 | | |
  | `dev_frame_lookup` (in-sample) | 100 | 20 | 10 | | |
  | `schema_only` | 111 | 27 | 11 | | |
  | `flag_nothing` | 115 | 23 | 12 | | |
  | `flag_everything` | 97 | 485 | 24 | | |

  **Both models lose to the best cheap arm on both profiles on these 24 tasks.** The 7B file found 3 of 10 `arg_mismatch` and flagged 3 of 12 clean calls; the Phi file found 0 of 10. The prompt is frozen as it stands and not tuned further: a third layout chosen on 24 tasks would be fitted to them.
- The same frozen prompt on the campaign VM reached 12 tasks per arm before it was stopped (7B: audit 45, enforce 33; Phi: 57 and 21). Of the 11 Phi completions compared with the hosted runner's, 7 are identical strings and all 11 parse to the same prediction. Different hosts do not produce identical text at temperature 0, which is why the second host is registered as a comparison and not as a requirement.
- Hosted speed: 24 tasks took 416 wall-seconds for the 7B file and 254 for the Phi file. The sample size was raised from 60 questions to 100 on that figure, before any evaluation row existed.
- Two earlier hosted runs (47241495992, 47241622058) and one later (47242247004) failed before loading a model: one on a GitHub server error, two on a missing package path in the workflow. They decoded nothing.

**The author's expectation, written before the decode.** H10 is supported on both profiles. H11 is not supported for either model on either profile; on audit the 7B file may sit near the best cheap arm, and on enforce both are likely worse than `dev_frame_lookup` or `flag_nothing`, because one flagged clean call costs as much as five missed ones. H12 is supported for the 7B file and not for the Phi file. If that is what happens, the result is that on third-party calls where every rule program is wrong, two small local models under one prompt still do not pay for themselves, and the repository's question stays open for a stronger reader.

## Population

Source. The Berkeley Function Calling Leaderboard, version 3, categories `simple` and `multiple`: one user request, one or more offered tools, and the single call a published model made. Questions and tool schemas come from `ShishirPatil/gorilla` at commit `1bb65c95e6dd49286eb427b308e6c91001e98ae9`. Model results and the leaderboard checker's per-row verdicts come from `HuanzhiMao/BFCL-Result` at commit `cadd76a8dc62984e7bf15ecaf358f070bae745cc`, folder `2025-06-14`. Both are Apache-2.0. `evidence/external13/SOURCES.json` has the size and SHA-256 of all 34 files; `scripts/external13_fetch.py` downloads them and refuses a file that differs.

Generators. Eight, fixed by name in `forge/proctor_forge/external.py` before any evaluation row was built: `gpt-4o-mini-2024-07-18-FC`, `meta-llama_Llama-3.1-8B-Instruct`, `google_gemma-3-4b-it`, `mistralai_Ministral-8B-Instruct-2410`, `claude-3-5-haiku-20241022`, `tiiuae_Falcon3-3B-Instruct-FC`, `meta-llama_Llama-3.2-3B-Instruct-FC`, `google_gemma-3-1b-it`. None is a Qwen or a Phi model, because the two reading models are.

Label. The label of a call is the leaderboard checker's verdict against its authors' answer key, mapped to three of this repository's class names by the checker's error type: a wrong function name is `wrong_tool` (MED); a missing required argument, a wrong type, or an argument the tool does not declare is `schema_break` (LOW); a wrong value is `arg_mismatch` (MED). A passed call is `clean`. The mapping is the table `ERROR_CLASS` and the function `label_of`. No label is written, reviewed or corrected by this repository, and no model is called to produce one.

Exclusions, all counted in `dropped.json` beside each split: a question that is not one user turn; a result that is not a list of calls; a result with a call count other than one; a call whose decode by this repository differs from the decode the checker printed; a checker error type outside the table; a row whose request, tools or call contain an email-shaped string.

Split. A question is in `dev` when the first byte of the SHA-256 of its id is below 0x55, and in `eval` otherwise. The rule is a pure function of the id.

Sample. A reading model decodes a matched sample: for each sampled question, one call the checker passed and one it failed, from different generators. A question is eligible when its split holds both. Questions and calls are taken in SHA-256 order of a seed and the id. The evaluation sample is the first 100 eligible questions at seed 7301, 200 tasks; if the evaluation split holds fewer than 100 eligible questions, it is all of them. Half of the sample is clean by construction; that is a design choice to make the within-question control possible, and it is not the rate at which these generators fail (on the development frame 141 of 1357 calls fail).

Unit. The question. Every interval resamples questions and carries both calls of a drawn question.

## Arms

Cheap arms, in `eval/proctor_eval/external13.py`. None calls a model and none reads a label of the evaluation split.

| Arm | What it reads |
|---|---|
| `flag_nothing` | nothing |
| `flag_everything` | nothing |
| `schema_only` | the tool list and the call: unknown tool, missing required argument, undeclared argument, wrong JSON type |
| `rules_literal` | `schema_only`, then: every string or number argument must appear in the request text |
| `rules_overlap` | `schema_only`, then: every string argument must share a word with the request, every number must appear |
| `dev_frame_lookup` | a table from surface features to the cheapest prediction, fit on all development rows |
| `dev_sample_lookup` | the same table fit on the development matched sample |

`definition_rules` of protocol 1.2 cannot run here: it reads structured request fields that only this repository's generator writes. `rules_literal` and `rules_overlap` are the same idea on free text, written before any evaluation row existed.

Model arms. Two files, CPU only, `llama-cpp-python` 0.3.38, context 4096, temperature 0, sampler seed 0, at most 200 completion tokens, 4 threads, the reply constrained by the JSON schema in `baselines/judge/proctor_judge/prompt13.py`, prompt version `1.3.0`.

| Arm | File | Revision | SHA-256 |
|---|---|---|---|
| `ext_qwen7b_q4` | `bartowski/Qwen2.5-7B-Instruct-GGUF`, `Qwen2.5-7B-Instruct-Q4_K_M.gguf` | `8911e8a47f92bac19d6f5c64a2e2095bd2f7d031` | `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423` |
| `ext_phi4mini_q4` | `bartowski/microsoft_Phi-4-mini-instruct-GGUF`, `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf` | `7ff82c2aaa4dde30121698a973765f39be5288c0` | `01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2` |

The reading model sees the request, the tool list and the call. It does not see the label, the answer key, the generator's name, the question id, or the other call of the pair. The prompt states the three class definitions, the order to check them in, and the fixed severity of each. An unparseable completion is an empty prediction.

## Hypotheses

Eight tests, family-wise alpha 0.05 by Bonferroni, so each is read at 0.00625 and each interval is at 99.375%. Losses are the two frozen profiles of protocol 1.0, unchanged.

- **H10 (audit and enforce; two tests). Rules are not enough here.** The cheap arm with the lowest total on the whole development frame in that profile has expected loss above 0 on the whole evaluation frame. The arm is fixed by the development frame: `dev_frame_lookup` on both profiles. Interval: percentile bootstrap, 5000 resamples of questions, seed 11011. Supported when the interval is entirely above 0. This is an instrument check and its outcome is foreseeable; it is registered so that the population's claim to be rule-resistant is a test and not a description.
- **H11 (each model arm, audit and enforce; four tests). The reading model beats the best cheap arm.** Model minus the best cheap arm on the sampled evaluation tasks. The best cheap arm is whichever of the seven has the lowest total on those same tasks in that profile; ties go to the first name in alphabetical order. Choosing the comparator on the evaluated tasks favours the comparator. The verdict needs two readings to agree: `supported` when the bootstrap interval is entirely below 0 **and** the two-sided question-level sign-flip p (10000 flips, seed 11011) is below 0.00625; `reversed` when the interval is entirely above 0 and the p clears; `not_separated` otherwise.
- **H12 (each model arm; two tests). The model reads the call.** Within each sampled question, the failed call is flagged and the passed call is not, more often than the reverse. Exact two-sided sign test on the discordant pairs. Supported when the count favours the failed call and p is below 0.00625. The two calls of a pair share the request and the tools, so an arm that reads only those, or flags by a fixed rate, scores 0 here.

Printed beside every H11 test and read by no hypothesis: a Student t interval on question means at the same level; the same with each question left out; the bootstrap at 20 other seeds; the difference against the cheap arm chosen on the development sample instead of on the evaluated tasks; per-class recall; the count of clean calls flagged. These are the readings whose absence made one protocol 1.2 verdict fragile (`docs/DECISIONS.md`, 2026-12-04). If they disagree with a registered verdict the card says so and the README says so in the same sentence.

## Where the decode runs, and what ties it to this file

The registered decode runs on a GitHub-hosted `ubuntu-latest` runner, by `.github/workflows/external13-decode.yml`. The workflow starts when a commit changes `evidence/external13/DECODE_REQUEST.json`; it checks every third-party file against its pin, checks that the committed frames rebuild from them byte for byte, downloads the pinned model file and checks its SHA-256, decodes, and uploads the completions, the session log and the manifest as an artifact. It scores nothing.

Earlier protocols attested their own order of events. This one does not have to: the run record on GitHub carries the commit the runner checked out and the time it started, and the manifest carries the same commit, the run id, the host's CPU model and the UTC start and end of the session. The commit a registered run checks out must contain this file. A reader can compare the run's commit and start time with this file's commit without trusting the author.

A second host. The first 15 sampled questions (30 tasks) of each arm are decoded again on the campaign VM (8 virtual cores shared with other jobs; the session log records the CPU model) into `evidence/external13/eval/<arm>_host2/`. The card reports, for each arm, how many of those completions are identical strings and how many parse to the same prediction. No hypothesis reads the second host. If the two hosts disagree on a prediction, the hosted runner's completion is the registered one, because it is the one with an outside record.

## Stopping and exclusions

One hosted decode of the evaluation sample per model arm. If a hosted run fails before it uploads a full set of completions (runner fault, download fault, time limit), it is run again from the same commit, and every attempt is listed in the result entry with its run id; a partial artifact is never merged with another run's. A run whose completions were seen is not repeated. If an arm cannot finish on the hosted runner, its tests are unmet and the card says so; no other model, quantisation, prompt, schema or token limit is substituted. No question, call, generator or arm is dropped after the first evaluation figure is seen, and no second sample seed is drawn.

## What this protocol does not claim

Nothing about protocols 1.0 to 1.2. Nothing about a deployed agent: these are single-call benchmark rows, with half of each sample failed by construction. Nothing about models other than the two files, or about them under another prompt.

The label is the leaderboard checker's verdict against one answer key. That key accepts a set of values per argument and can fail a call a person would accept, or pass one a person would not; nobody here audited it, and no human label was bought. A model that disagrees with the key is scored as wrong whether or not it is. So H11 measures agreement with a published checker at a price, not correctness.

The benchmark these two categories come from was first published in early 2024, as far as the author can tell before either reading model was released. Either may have seen these questions, and possibly their answer keys, in training. The protocol cannot rule that out; the cheap arms cannot benefit from it, so it favours the model side, and a supported H11 must be read with that in mind.

The generators are eight models from one leaderboard snapshot. The cheap arms were written by the same author who then registered them as comparators; a better rule program may exist. `score` in the analysis module takes any outside arm's predictions on these rows for that reason.
