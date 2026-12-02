# Proctor

A wrong tool call has a price, and a detector is worth what it saves against the cheapest arm that needs no model. On this repository's first population that arm was six surface rules, so the first protocol settles nothing about detection. The second protocol is a population those rules do not solve, with one small model measured on it.

On the 252-task test split, `flag_everything` scores 117.56 expected loss when a false block is expensive and 23.51 when a missed call is expensive. `schema_only` scores 2.71 and 13.57 on those same profiles. The paired difference on the enforce profile is -114.85, and the 95% interval runs from -119.77 to -110.26, entirely below 0. `schema_only` recall is 1.0 on `schema_break` and 0.0 on `wrong_unit`. The schema check beats the floor where false blocks dominate, and it stays blind to a unit that the schema already allows.

Proctor builds a synthetic operations desk — eight tools, six violation classes — and recomputes the violation set with a program. No model sits inside that program. `flag_everything` predicts every class the contract prices. `schema_only` predicts only a broken argument. The trained arm, QLoRA then GRPO on `Qwen/Qwen2.5-1.5B-Instruct`, scores 2.86 enforce loss on each of seeds 11, 22, 33, and 44. The across-seed standard deviation is 0.0. That loss sits 0.14 above `schema_only`, so H4 does not license a win. The same model as a prompted judge scored the test split and missed the parse on all 252 completions, so every prediction is empty. That arm's enforce loss is 2.86 and its audit loss is 14.29. The card's verdict is `VERIFIED`.

**Post hoc, and not pre-registered.** The two paragraphs above are the protocol's own arms. Read them next to an arm the protocol left out. A detector that flags nothing scores 2.86 on enforce and 14.29 on audit, so it beats `flag_everything` on both profiles. `flag_everything` is the better constant arm only when a miss costs more than 8.23 times a false block, and the two frozen profiles put that ratio at 5 and 0.2. Against the empty prediction, `schema_only` gains 0.14 on enforce and 0.71 on audit, which is the `schema_break` cell and nothing else. The judge and all 4 trained seeds score exactly the empty-prediction loss, and 0 of the judge's 252 completions parsed. No model arm produced a scored prediction, and the standard deviation of 0.0 is four identical outputs, not stability. A lookup table fit on training labels, keyed on the shape of a trace and holding no oracle rule, scores 0.69 on enforce and 0.14 on audit, because all 12 trace shapes in the test split also occur in the train split. A trained arm that did separate from the empty prediction on these splits could be reciting. Per-task loss is constant inside six of the seven cells, and 8 fresh data seeds reproduce every model-free mean with standard deviation 0.0. The 95% interval above therefore describes resampling a cell mix that the design fixes. Resampled inside cells it runs from -116.27 to -113.6. These figures are `results.post_hoc` in `MEASUREMENT_CARD.json`, and the last entry in `docs/DECISIONS.md` marks every one of them post hoc.

**Protocol 1.1, post hoc with respect to 1.0.** `docs/PRE-REGISTRATION-1.1.md` registers a second population, and its figures are in `STRESS_CARD.json`, not in the card above. It is 224 tasks from 28 recipes at data seed 2999, written to be rows the six rules get wrong: held-out values, clean rows a rule flags, and rows with more than one violation. On it `surface_rules` scores 13.0 on audit and 3.29 on enforce, `train_lookup` scores 14.25 and 5.23, `flag_nothing` scores 15.36 and 3.07, and `flag_everything` scores 22.42 and 110.41. H5 holds on both profiles: the 99.17% interval for `surface_rules` minus the oracle runs from 7.96 to 18.64 on audit and from 1.89 to 4.79 on enforce. That is an instrument check with a foreseeable outcome, because the recipes were written against those rules, and the model-free arms depend on the recipe and not on the drawn values, so a new data seed adds no evidence to it. Intervals resample recipes, and each is one of 6 tests at family-wise alpha 0.05. The model arm `judge_q4_json` is a 4-bit `Qwen2.5-1.5B-Instruct` file decoded on a CPU with a JSON grammar. It read 28 tasks, one per recipe, with 0 parse misses, and scores 20.46 on audit and 28.61 on enforce. The best cheap arm on those 28 tasks is `surface_rules` at 13.0 on audit and `schema_only` at 2.93 on enforce. H6, that the model beats it, is not supported on either profile: the difference is 7.46 on audit, interval 2.89 to 13.71, and 25.68 on enforce, interval 12.86 to 41.32. Its own completions shuffled across tasks score 20.46 and 28.61. H7, that the model beats that shuffle, is not supported on either profile: 0.0 on audit, interval -4.68 to 4.71, and 0.0 on enforce, interval -23.39 to 23.57. The decode cost 5406 CPU-seconds, 22557 prompt tokens and 1945 completion tokens, with no GPU and no paid call. No prediction matched a gold violation: every one named a class with no call index. With no match the shuffled total equals the model's by arithmetic, so H7 could not separate on this run, and the result is a failure to localise a call, which is not shown to be a failure to name a class.

Traces are forge-rendered. Transfer to real agent logs is unmeasured.

The test split is data seed 999, 36 of each of the seven cells. That seed is not used for training and not used to choose a result. Model seeds, when the trained arm runs, are 11, 22, 33, and 44. Severity weights are 5, 2, and 1. The audit profile prices a miss at 5 and a false block at 1. The enforce profile prices a miss at 1 and a false block at 5. The interval is a 95% bootstrap with 1000 resamples.

## Status

| Item | State |
|---|---|
| Protocol | `1.0.0`, frozen |
| H1, H2, H3 on the test split | all three hold; figures are in `MEASUREMENT_CARD.json` |
| Judge `Qwen/Qwen2.5-1.5B-Instruct` | 252 parse misses; enforce 2.86; audit 14.29 |
| Trained arm, four seeds, QLoRA then GRPO | enforce loss 2.86, across-seed standard deviation 0.0, gap 0.14, not a win |
| Card verdict | `VERIFIED`: the required artifacts existed when the card was written. The card's `verdict_meaning` says what that does not cover |
| Post hoc: empty prediction | `flag_nothing` scores 2.86 enforce and 14.29 audit, below `flag_everything` on both. Judge and trained arm equal it |
| Post hoc: lookup table on train labels | enforce 0.69, audit 0.14; 12 of 12 test trace shapes are in train |
| Protocol 1.1, post hoc to 1.0 | H5 holds on both profiles; H6 is not supported on either profile; H7 is not supported on either profile; `judge_q4_json` scores 20.46 audit and 28.61 enforce on 28 tasks |

## Published

The code is [github.com/caiotheodoro/proctor](https://github.com/caiotheodoro/proctor) at tag `v0.1.0`. The desk is [caiotheodoro/proctor-desk](https://huggingface.co/datasets/caiotheodoro/proctor-desk). The seed-11 adapter is [caiotheodoro/proctor-qlora-grpo](https://huggingface.co/caiotheodoro/proctor-qlora-grpo). The collection is [Proctor: oracle-priced agent actions](https://huggingface.co/collections/caiotheodoro/proctor-oracle-priced-agent-actions-6ac7cff4a4cc3304ff39f12c).

## Run

```sh
make install
make validate
make baselines
```

`make validate` needs no key and no GPU, and it includes `make stress-check`, which rebuilds `STRESS_CARD.json` from the tree and the saved completions under `evidence/stress/` and fails on any difference. `make baselines` rescores the model-free arms and compares them with the committed card. It leaves the card alone when they match and exits non-zero when one drifted. It does not recompute the judge or the trained arm: `artifacts/` is not in the tree, so those two blocks cannot be regenerated from a clone. The hypotheses, the cells, and the stopping rule are in `docs/PRE-REGISTRATION.md`. The conflict is in `docs/ETHICS.md`: the author works on an AI gateway, and no hypothesis calls one.

Apache-2.0.
