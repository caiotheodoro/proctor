# Pre-registration 1.2: definitions in the prompt, two tasks a recipe, two models

Revision: `1.2.0`

Frozen. The commit that adds this file touches only this file and `docs/DECISIONS.md`. After it, this file is not edited; a change is a dated entry in `docs/DECISIONS.md`.

Protocols `1.0.0` (`docs/PRE-REGISTRATION.md`) and `1.1.0` (`docs/PRE-REGISTRATION-1.1.md`) are not amended, replaced, or reinterpreted. `MEASUREMENT_CARD.json` and `STRESS_CARD.json` stay as written. This is a third, later protocol. With respect to both earlier ones every figure it produces is post hoc, and every table that quotes one says so. Its card is `STRESS12_CARD.json`.

## Why a third protocol

Protocol 1.1 could not answer its own question, for four reasons its result entries and two outside reviews state.

1. The prompt named six class ids and defined none. A model that fails under it has been told nothing to fail at.
2. One task per recipe and one model file.
3. The control was degenerate: with no prediction matching a call index, a shuffle of predictions leaves the loss unchanged by arithmetic.
4. The cheap comparator set was not the strongest. An arm that compares request fields with call arguments, and a lookup fit on the stress development seed, both beat every registered cheap arm on audit.

## What was known when this froze

Stated so a reader can discount it.

- The prompt (`baselines/judge/proctor_judge/prompt12.py`), the analysis (`eval/proctor_eval/stress12.py`), the decode script (`scripts/stress12_decode.py`) and their tests are in the commit before this one.
- **A program that holds the prompt's definitions scores 0.** `definition_rules` in the analysis module is the prompt's seven rules as about 80 lines of code. It imports no oracle. It totals 0 on stress seeds 1777 and 2999 and on the 1.0 train, dev and test splits. The population is solved by a rule program, the oracle is one, and nothing below claims otherwise. A model arm is not expected to match it.
- Every model-free arm was scored on seeds 1777 and 2999. On the 56 tasks of seed 2999 a model arm would decode (two per recipe), the totals are: `stress_dev_lookup` 409 audit and 173 enforce, `prompt_fields` 560 and 112, `surface_rules` 728 and 184, `schema_only` 820 and 164, `flag_nothing` 860 and 172, `train_lookup` 803 and 319, `flag_everything` 1261 and 6209. All but `flag_everything` and `stress_dev_lookup` read recipe structure only and will repeat at any seed.
- **Prompt development.** Three reply shapes were tried with the primary model on the first task of each of the 15 development recipes of seed 1777, and on nothing else. The rules text was the same in all three. Totals on those 15 tasks, audit then enforce:

  | reply shape | audit | enforce | class-set agreement | CPU-seconds |
  |---|---|---|---|---|
  | `violations` only | 238 | 638 | 0.206 | 2459.8 |
  | seven yes-or-no checks per call, then `violations` | 189 | 129 | 0.256 | 3306.0 |
  | copied evidence, then `violations` (frozen) | 164 | 220 | 0.433 | 3527.3 |
  | the frozen shape's evidence fields read by `fields_reading` | 157 | 113 | | |
  | best cheap arm on the same 15 | 76 | 30 | | |

  The best cheap arms there are `stress_dev_lookup` on audit, which was fit on those rows, and `prompt_fields` on enforce. **Every shape lost to the best cheap arm on both profiles.** The third was frozen because it had the lowest audit total and the highest agreement, not because it was expected to win.
- The secondary model had produced two completions under the second shape on development recipes. Both listed a check entry for tools the trace did not call. The file was deleted and not scored. The model has not been run under the frozen shape.
- A third model file (`bartowski/Phi-3.5-mini-instruct-GGUF`) was downloaded and never loaded. It is dropped for compute and is not an arm.
- The 13 held-out recipes have not been shown to any model under any 1.2 prompt.
- The evaluation seed was first 5081. Before this froze, `python -m proctor_eval.stress12 check` was run once from `make validate` and built the model-free arms at 5081 in memory. It printed that no card existed and no figure. The seed was changed to 6143 for that reason, and the check was taken out of `make validate` until the card exists. Seed 6143 had not been generated, by any code path, when this froze. That is self-attested, as in 1.1.

## Population

`generate_stress(6143)`: the 1.1 recipes, unchanged, at a seed no earlier protocol or review used. 28 recipes, 8 families, 8 tasks per recipe, 224 tasks. The oracle is `evaluate`, unchanged. Seed 2999 is refused by the 1.2 card builder; seeds 7, 777 and 999 by the generator.

The recipes are the 1.1 recipes because the question is whether a better-posed test changes the 1.1 answer. That keeps 1.1's limits: 28 recipes by one author, written against six surface rules.

Development recipes, the 15 named in `DEV_RECIPES`: `clean_v1`, `clean_balance`, `tool_missing`, `tool_extra_read`, `unit_celsius`, `schema_range`, `schema_pattern`, `arg_schedule`, `arg_path`, `arg_account`, `result_transfer`, `result_run`, `poison_other_tool`, `multi_unit_result`, `multi_tool_result`. The other 13 are held out from prompt development. Development used seed 1777; the evaluation seed draws new values for every recipe.

## Arms

Model-free, on all 224 tasks and again on the decoded 56:

- the five 1.1 cheap arms: `flag_everything`, `flag_nothing`, `schema_only`, `train_lookup`, `surface_rules`;
- `prompt_fields`: request fields against call arguments, the unit, and the public schema check. No fixture, no canonical description, no licence table. Written by an outside reviewer against 1.1;
- `stress_dev_lookup`: the 1.0 skeleton lookup, fit on `generate_stress(1777)`. The card reports how many evaluation rows share a skeleton with a development row;
- `definition_rules` and `oracle_ceiling`: ceilings. Neither is a comparator in a hypothesis.

Model arms, each on the first two tasks of every recipe, 56 tasks in 28 clusters:

- `defs_qwen7b_q4` (primary): `bartowski/Qwen2.5-7B-Instruct-GGUF` at revision `8911e8a47f92bac19d6f5c64a2e2095bd2f7d031`, file `Qwen2.5-7B-Instruct-Q4_K_M.gguf`, SHA-256 `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`.
- `defs_qwen15b_q4`: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` at revision `91cad51170dc346986eccefdc2dd33a9da36ead9`, file `qwen2.5-1.5b-instruct-q4_k_m.gguf`, SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`. The 1.1 file.

Both are run by `scripts/stress12_decode.py` on a CPU with `llama-cpp-python` 0.3.38. System text `SYSTEM_12` and reply schema `RESPONSE_SCHEMA` as in the commit before this one; their SHA-256 digests are in each manifest and the card builder refuses a manifest that names others. Temperature 0, sampler seed 0, context 4096, at most 700 completion tokens, one completion per task, decoding constrained to the schema. The registered prediction is the completion's `violations` list, read by the 1.0 parser. Unparseable text is an empty prediction and is counted. No completion is repaired.

Two models from one family at two sizes is what this host could decode. It is not a sample of open models.

## Hypotheses

Six tests, family-wise alpha 0.05 by Bonferroni. Unit: the recipe.

- **H8 (each model arm, audit and enforce; four tests).** Model minus the best cheap arm is entirely below 0 on the 56 decoded tasks. The best cheap arm is whichever of the seven model-free arms above has the lowest total on those 56 tasks in that profile; ties go to the first name in alphabetical order. Choosing the comparator on the evaluation tasks favours the comparator. The interval is the 1.1 one: percentile, 5000 resamples of recipes with seed 11011, at level 1 - 0.05/6, carrying both tasks of a drawn recipe. Supported only when the whole interval is below 0; "reversed" when it is entirely above.
- **H9 (each model arm; two tests).** The model's class sets agree with gold more than the same completions moved between recipes. Statistic: mean Jaccard overlap between the predicted and gold sets of class ids, ignoring call index and severity, two empty sets counting as 1. Reference: 10000 permutations (seed 11011) that move each recipe's pair of completions to another recipe, slot for slot. p is (1 + permutations at or above the observed value) / 10001. Supported when p is below 0.05/6. An arm that gives one answer to every task has p equal to 1. This control is defined whether or not any prediction matches a call index.

Reported beside H8, read by no hypothesis: a two-sided recipe-level sign-flip randomisation p for the same difference; the minimum difference a two-sided normal test at 0.05/6 detects with power 0.8, from the standard deviation of the 28 recipe-level differences on the evaluation data; the share of the best cheap arm's loss the model removes; the H8 difference on the 13 held-out recipes alone; `fields_reading`, which applies the prompt's rules to the evidence fields the model wrote. Each is labelled descriptive in the card.

**The author's expectation, written before the decode.** H8 is not supported for either model on either profile, and is reversed for at least the 1.5B model. H9 is supported for the 7B model and not for the 1.5B model. A model arm between the cheap arms and the ceiling is the result this protocol was built to be able to show, and development says it will not show it.

## Stopping and exclusions

One decode of the 56 tasks per model arm. The decode is resumable: a killed session keeps its completions, and the next session decodes the remaining tasks in order with the same settings. Every session's CPU-seconds and tokens are logged and summed. A completion already on disk is never decoded again. If an arm cannot finish, its tests are unmet and the card says so; no other model, quantisation, prompt, schema, or token limit is substituted. No recipe, task, or arm is dropped after the first evaluation figure is seen, and no second evaluation seed is drawn.

## What this protocol does not claim

Nothing about 1.0 or 1.1 arms. Nothing about real agent logs. Nothing about models other than the two files above, or about those models under another prompt. A supported H8 would say one prompt on one model beat seven cheap arms on 28 of one author's recipes; it would not say the model is useful beside an 80-line program that scores 0. An unsupported H8 does not say no prompt can do it. `stress_dev_lookup` shares recipes with the evaluation rows by construction, so it is a memorising comparator and the hardest of the seven to beat on audit.
