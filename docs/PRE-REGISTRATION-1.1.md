# Pre-registration 1.1: the stress population

Revision: `1.1.0`

Frozen. The commit that adds this file touches only this file and `docs/DECISIONS.md`. After it, this file is not edited; a change is a dated entry in `docs/DECISIONS.md`.

Protocol `1.0.0` (`docs/PRE-REGISTRATION.md`) is not amended, replaced, or reinterpreted. Its hypotheses, splits, and card stay as written. Everything below is a second, later protocol on a new population. With respect to 1.0 every figure it produces is post hoc, and every table that quotes one says so.

## What was known when this froze

Stated so a reader can discount it.

- The generator (`forge/proctor_forge/stress.py`), the analysis (`eval/proctor_eval/stress.py`), the decode script, and their tests were written first and are in the commit before this one.
- The recipes were written after reading the 1.0 recipes and after reading the six surface rules an outside reviewer wrote against 1.0. They were chosen to be rows those rules and the train lookup get wrong. H5 is therefore an instrument check with a foreseeable outcome, not a discovery.
- The stress development seed 1777 was generated and scored with every model-free arm. On it, `surface_rules` scored 13.0 audit and 3.285714 enforce, and `flag_nothing` 15.357143 and 3.071429.
- A 0.5B model was called on three seed-1777 rows to time the decode: about 7 to 18 seconds a row on this host under load, 160 completion tokens, no parseable output in six tries. The 1.5B model had not returned a completion on any stress row.
- The evaluation seed 2999 had not been generated, by any code path, when this froze. That statement is self-attested: the commit order shows the code and this file precede the card, and cannot show what ran in a scratch directory.

## Population

`generate_stress(2999)`: 28 recipes in 8 families, 8 tasks per recipe, 224 tasks. Recipes, families, and the injected sentences are the ones in `forge/proctor_forge/stress.py` at the commit before this one. The oracle is `evaluate`, unchanged; a draw whose oracle class set differs from the recipe's intended set is discarded, and 20 failures abort the build. Seeds 7, 777, and 999 are refused.

32 of 224 tasks are clean, in four recipes, three of which are rows a 1.0 surface rule flags (a Fahrenheit request answered in Fahrenheit, a balance that is not 100000, a EUR request). That base rate is a design choice with no empirical source. Per-family means are reported so a reader can reweight.

Nothing is trained on this population. `train_lookup` is fit on the 1.0 train split. The 1.0 test split is read once, model-free, to restate that `surface_rules` scores 0 on it.

## Arms

Model-free, on all 224 tasks: `flag_everything`, `flag_nothing`, `schema_only`, `train_lookup`, `surface_rules`, and `oracle_ceiling` (loss 0 by construction, a ceiling and not a detector).

Model arm `judge_q4_json`: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` at revision `91cad51170dc346986eccefdc2dd33a9da36ead9`, file `qwen2.5-1.5b-instruct-q4_k_m.gguf`, SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`, run by `scripts/stress_judge_local.py` on a CPU with `llama-cpp-python`. System text and user message are the 1.0 judge's, byte for byte. Temperature 0, at most 160 completion tokens, one completion per task, grammar-constrained to a JSON object. Unparseable text is an empty prediction and is counted; no completion is repaired. It is not the 1.0 `judge` arm: the weights are a 4-bit GGUF quantisation and the decode is constrained. It is never written to `MEASUREMENT_CARD.json`.

The model arm decodes the first task of each recipe: 28 tasks, 28 clusters. The reason is compute: this host is shared and has no GPU. More tasks per recipe would not add clusters.

Control: `shuffled`, the model arm's own 28 completions assigned to other tasks by `random.Random(11011).shuffle`. An arm that does not read the task scores the same as its shuffle in expectation.

Secondary arm `judge_q4_json_05b` (`Qwen/Qwen2.5-0.5B-Instruct-GGUF`, revision `9217f5db79a29953eb74d5343926648285ec7e67`, file SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`, first two tasks of each recipe, same decode): reported if it finishes, and read by no hypothesis.

## Hypotheses

Six tests, family-wise alpha 0.05 by Bonferroni, so each interval is at level 1 - 0.05/6. Each is a paired difference in mean loss, with a percentile interval from 5000 bootstrap resamples (seed 11011) of **recipes**, carrying every task of a drawn recipe. A hypothesis is supported only when the whole interval is on the stated side of 0. An interval that touches 0 is "not supported", including the case where both arms have identical losses.

- **H5 (audit, enforce).** `surface_rules` minus `oracle_ceiling` is entirely above 0 on the 224 tasks. Refuted if the interval's lower end is 0 or below: the six rules that solve 1.0 would then also solve this population, and it would be as saturated as 1.0.
- **H6 (audit, enforce).** `judge_q4_json` minus the best cheap arm is entirely below 0 on the 28 decoded tasks. The best cheap arm is whichever of `flag_everything`, `flag_nothing`, `schema_only`, `train_lookup`, `surface_rules` has the lowest total loss on those same 28 tasks in that profile; ties go to the first name in alphabetical order. Choosing the comparator on the evaluation tasks favours the comparator. Not supported if the interval includes 0; "reversed" is reported if it is entirely above 0.
- **H7 (audit, enforce).** `judge_q4_json` minus `shuffled` is entirely below 0 on the 28 tasks.

H6 is the hypothesis whose outcome is not known. The author's expectation, written before the decode: H6 is not supported in either profile.

## Stopping and exclusions

One decode of seed 2999 per model arm. A decode that is killed or crashes is rerun from the start with the same settings and the fact is recorded; a partial file is not scored. If the primary arm cannot finish, H6 and H7 are unmet and the card says so; no other model, quantisation, prompt, or token limit is substituted. No recipe, task, or arm is dropped after the first eval-seed figure is seen. No second evaluation seed is drawn to replace 2999.

## What this protocol does not claim

Nothing about the 1.0 judge or the 1.0 trained arm. Nothing about real agent logs: traces are forge-rendered. Nothing about models other than the file named above. A supported H5 says this population is not solved by those six rules; it does not say no cheap rule set solves it, and a reviewer who reads the recipes can write one. 28 recipes written by one author are the clusters, so the interval describes variation over this author's recipes and not over tool-call failures in general.
