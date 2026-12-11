<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mark-dark.svg">
    <img src="docs/assets/mark-light.svg" alt="" width="84" height="84" align="absmiddle">
  </picture>
  &nbsp;proctor
</h1>

<p align="center"><strong>A gateway can prove an agent was allowed to call a tool. Proctor prices whether the call was the right one.</strong></p>

<p align="center">
  <a href="https://github.com/caiotheodoro/proctor/actions/workflows/validate.yml"><img src="https://img.shields.io/github/actions/workflow/status/caiotheodoro/proctor/validate.yml?branch=main&amp;label=validate&amp;style=flat-square&amp;labelColor=111111" alt="validate workflow status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-666660?style=flat-square&amp;labelColor=111111" alt="license: Apache"></a>
  <a href="https://huggingface.co/datasets/caiotheodoro/proctor-desk"><img src="https://img.shields.io/badge/dataset-proctor--desk-666660?style=flat-square&amp;labelColor=111111" alt="dataset: proctor-desk on Hugging Face"></a>
</p>

<p align="center"><a href="#run"><strong>Run</strong></a> · <a href="#later-protocols">Protocols</a> · <a href="#history-protocol-one-zero">History</a> · <a href="#status">Status</a> · <a href="#limits">Limits</a></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
    <img src="docs/assets/hero-light.svg" alt="Price tags on two strings, one row per arm and one column per kind of wrong call. A tag is as long as the arm's errors cost on one task when a false block is expensive: flag everything hangs six long tags, schema only hangs six stubs, one of them with no body at all. The longest tag and the empty stub below it carry their values, one hundred eighty and zero." width="1000">
  </picture>
</p>

A wrong tool call has a price, and a detector is worth what it saves against the cheapest arm that needs no model. On this repository's first population that arm was six surface rules, so the first protocol settles nothing about detection.

**Stakes.** The user is the operator of an agent gateway who must allow or block each call. On the 1.0 test split the only money-moving violation changes a transfer by 0.01 dollars, while one false block costs the operator 5.37 dollars of reviewer time at an assumed 5 minutes and the BLS median wage for software developers, QA analysts and testers (`docs/STAKES.md`, `evidence/costs.json`). Priced in dollars at the central inputs, `train_lookup` is cheaper than `flag_nothing` on the 1.0 test split, post hoc (`evidence/costs.json`).

The later protocols ask the question on populations those rules do not solve, the last one on calls this repository did not write. On the earlier populations no model arm has beaten the cheapest arm; the fresh-population result below is cost-ratio dependent, and its semantic-reading control is not licensed.

## Later protocols

Each later protocol in plain terms, oldest first. The Status table below gives the verdict of each in one row, and the linked detail carries every figure.

**Protocol 1.1, post hoc with respect to 1.0.** It asked whether six surface rules failed on a second synthetic population written against them. The population held out values, included clean rows a rule flagged, and mixed multiple violations. H5 held, but the model arm did not beat the best cheap arm or its own shuffle. The floor was the best cheap arm in `STRESS_CARD.json`. [Detail](docs/PROTOCOLS.md#protocol-one-one).

**Protocol 1.2, post hoc with respect to 1.0 and 1.1.** It repeated the stress question with every class definition in the prompt and the first protocol's faults removed. The population was another synthetic stress corpus, decoded by two pinned local model files. A short rule program solved the population, neither model beat the cheap comparator floor, and one audit separation did not survive second readings. The floor was the best cheap arm in `STRESS12_CARD.json`. [Detail](docs/PROTOCOLS.md#protocol-one-two).

**Second readings of protocol 1.2, post hoc.** The question was whether the registered audit reversal for the larger file survived a different interval method. The population was the same recipe-level stress evidence. Three of four readings agreed under every method, but that one test read as worse on the point estimate and not separated. The floor remained the registered bootstrap verdict it qualified. [Detail](docs/PROTOCOLS.md#protocol-one-two).

**Protocol 1.3, post hoc with respect to 1.0, 1.1 and 1.2.** It asked whether cheap arms and local models priced third-party function calls correctly. The population was public leaderboard calls labelled by that leaderboard's checker. The development-chosen lookup was supported on both profiles, while both local models were reversed against the cheap floor and only one file preferentially flagged failed calls. The floor was the best cheap arm in `EXTERNAL13_CARD.json`. [Detail](docs/PROTOCOLS.md#protocol-one-three).

**Protocol 1.4, post hoc with respect to 1.0, 1.1, 1.2 and 1.3.** It asked whether tasks from the preceding external protocol are re-read by one pinned public file under two prompts and can separate reads from calls. The population was the checkpointed rows; both registered VM prompt arms are now complete, with descriptive hosted reproductions, not registered VM evidence. The reader-reads-call control held for both arms, but enforce readings were reversed against both fixed comparators and audit wins over doing nothing were not separated from schema checking. The file-blinded checker-label audit was descriptive, the registered human audit remains unmet, and the floor was the fixed cheap comparators in `EXTERNAL14_CARD.json`. [Detail](docs/PROTOCOLS.md#protocol-one-four).

**Protocol 1.5, post hoc with respect to 1.0, 1.1, 1.2, 1.3 and 1.4, and descriptive only after corrective demotion.** It asked whether fresh third-party live calls would support the same model reading. The population was a fresh public function-calling frame, but the frozen frame cluster assignment is off-unit after post-hoc review, and the only decode used a mixed thread configuration and is demoted to descriptive non-registered evidence. Descriptively the result is cost-ratio dependent, and the reader-reads-call claim is not licensed because a cheap surface control exceeds both models. The floor was the fixed cheap comparators in `EXTERNAL15_CARD.json`. [Detail](docs/PROTOCOLS.md#protocol-one-five).

**Protocol 1.6, post hoc with respect to 1.0, 1.1, 1.2, 1.3, 1.4 and 1.5, and read-only after post-hoc corrective review.** It asked whether paired tau trajectory outcomes could support a narrow census measurement. The population was the frozen retail asset's pinned records. The census passed its implementation feasibility gate, but post-hoc duplicate-unit review made the frozen cluster arithmetic invalid as written, so the lane is read-only and no model evidence exists. The floor is absent because no decode or final card is admitted. [Detail](docs/PROTOCOLS.md#protocol-one-six).

<a id="history-protocol-one-zero"></a>

## History: protocol 1.0

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig-loss-dark.svg">
    <img src="docs/assets/fig-loss-light.svg" alt="Bar chart of expected loss by arm on the test split, for the enforce and audit cost profiles. The figures are the ones in the paragraphs and the Status table below." width="720">
  </picture>
</p>

Expected loss by arm on the test split, both cost profiles on one scale. Muted bars are post hoc arms, and the trained arm has an enforce figure only. Every number is read from `MEASUREMENT_CARD.json` by `python3 scripts/make_readme_figure.py`.

On the 252-task test split, `flag_everything` scores 117.56 expected loss when a false block is expensive and 23.51 when a missed call is expensive. `schema_only` scores 2.71 and 13.57 on those same profiles. The paired difference on the enforce profile is -114.85, and the 95% interval runs from -119.77 to -110.26, entirely below 0. `schema_only` recall is 1.0 on `schema_break` and 0.0 on `wrong_unit`. The schema check beats the floor where false blocks dominate, and it stays blind to a unit that the schema already allows.

Proctor builds a synthetic operations desk — eight tools, six violation classes — and recomputes the violation set with a program. No model sits inside that program. `flag_everything` predicts every class the contract prices. `schema_only` predicts only a broken argument. The trained arm, QLoRA then GRPO on `Qwen/Qwen2.5-1.5B-Instruct`, scores 2.86 enforce loss on each of seeds 11, 22, 33, and 44, a historical output of the former mismatched chat serialization (`docs/DECISIONS.md`, 2026-12-09). The across-seed standard deviation is 0.0. That loss sits 0.14 above `schema_only`, so H4 does not license a win. The same model as a prompted judge scored the test split and missed the parse on all 252 completions, so every prediction is empty. That arm's enforce loss is 2.86 and its audit loss is 14.29. The card's verdict is `VERIFIED`.

**Post hoc, and not pre-registered.** The two paragraphs above are the protocol's own arms. Read them next to an arm the protocol left out. A detector that flags nothing scores 2.86 on enforce and 14.29 on audit, so it beats `flag_everything` on both profiles. `flag_everything` is the better constant arm only when a miss costs more than 8.23 times a false block, and the two frozen profiles put that ratio at 5 and 0.2. Against the empty prediction, `schema_only` gains 0.14 on enforce and 0.71 on audit, which is the `schema_break` cell and nothing else. The judge and all 4 trained seeds score exactly the empty-prediction loss, and 0 of the judge's 252 completions parsed. No model arm produced a scored prediction, and the standard deviation of 0.0 is four identical outputs, not stability.

**Post hoc, and not pre-registered.** A lookup table fit on training labels, keyed on the shape of a trace and holding no oracle rule, scores 0.69 on enforce and 0.14 on audit, because all 12 trace shapes in the test split also occur in the train split. A trained arm that did separate from the empty prediction on these splits could be reciting. Per-task loss is constant inside six of the seven cells, and 8 fresh data seeds reproduce every model-free mean with standard deviation 0.0. The 95% interval above therefore describes resampling a cell mix that the design fixes. Resampled inside cells it runs from -116.27 to -113.6. These figures are `results.post_hoc` in `MEASUREMENT_CARD.json`, and the last entry in `docs/DECISIONS.md` marks every one of them post hoc.

The test split is data seed 999, 36 of each of the seven cells. That seed is not used for training and not used to choose a result. Model seeds, when the trained arm runs, are 11, 22, 33, and 44. Severity weights are 5, 2, and 1. The audit profile prices a miss at 5 and a false block at 1. The enforce profile prices a miss at 1 and a false block at 5. The interval is a 95% bootstrap with 1000 resamples.

## Status

| Item | State |
|---|---|
| Protocol | `1.0.0`, frozen |
| H1, H2, H3 on the test split | all three hold; figures are in `MEASUREMENT_CARD.json` |
| Judge `Qwen/Qwen2.5-1.5B-Instruct` | 252 parse misses; enforce 2.86; audit 14.29 |
| Trained arm, four seeds, QLoRA then GRPO | enforce loss 2.86, across-seed standard deviation 0.0, gap 0.14, not a win; historical output of the former mismatched chat serialization (`docs/DECISIONS.md`, 2026-12-09) |
| Card verdict | `VERIFIED`: the required artifacts existed when the card was written. The card's `verdict_meaning` says what that does not cover |
| Post hoc: empty prediction | `flag_nothing` scores 2.86 enforce and 14.29 audit, below `flag_everything` on both. Judge and trained arm equal it |
| Post hoc: lookup table on train labels | enforce 0.69, audit 0.14; 12 of 12 test trace shapes are in train |
| Protocol 1.1, post hoc to 1.0 | H5 holds on both profiles; H6 is not supported on either profile; H7 is not supported on either profile; `judge_q4_json` scores 20.46 audit and 28.61 enforce on 28 tasks |
| Protocol 1.2, post hoc to 1.0 and 1.1 | H8 for `defs_qwen7b_q4` is reversed on both profiles; H9 for `defs_qwen7b_q4` holds; H8 for `defs_qwen15b_q4` is reversed on both profiles; H9 for `defs_qwen15b_q4` is not supported; `definition_rules` scores 0.0 |
| Second readings of protocol 1.2, post hoc | 3 of the 4 H8 tests agree under every reading; `defs_qwen7b_q4` on audit does not, and reads as not separated (`STRESS12_SENSITIVITY.json`) |
| Protocol 1.3, post hoc to 1.0, 1.1 and 1.2 | third-party calls; H10 is supported on both profiles; H11 is reversed for `ext_qwen7b_q4` and for `ext_phi4mini_q4` on both profiles; the registered dev-chosen-arm reading disagrees with the reversed verdict on enforce for both files; H12 is supported for `ext_qwen7b_q4` and not supported for `ext_phi4mini_q4` (`EXTERNAL13_CARD.json`) |
| Protocol 1.4, post hoc to 1.0, 1.1, 1.2 and 1.3 | both registered VM prompt arms complete; H13 is cost-profile dependent; H14 is supported for both arms; the descriptive prompt comparison includes zero on both profiles; strict hosted reproduction agreement is reported; registered human audit unmet (`EXTERNAL14_CARD.json`) |
| Protocol 1.5, post hoc to 1.0, 1.1, 1.2, 1.3 and 1.4 | no registered H15/H16 model-arm evidence: the frozen frame cluster assignment is off-unit and the only decode mixed generation 3 threads with batch/prompt-processing 8 threads, so the outputs are descriptive non-registered evidence; descriptively H15 is cost-ratio dependent and H16's reader-reads-call claim is not licensed because a cheap surface control exceeds both models; registered human audit unmet (`EXTERNAL15_CARD.json`) |
| Protocol 1.6, post hoc to 1.0, 1.1, 1.2, 1.3, 1.4 and 1.5 | stage-0 census is `FEASIBLE` with 116 pair-eligible clusters against a requirement of 83, but the tau lane is read-only after post-hoc duplicate-unit review; feasibility is not model or wrongness evidence and no decode or final card exists (`evidence/external16/FEASIBILITY.json`) |

## Run

```sh
make install
make validate
make baselines
```

`make validate` needs no key and no GPU, and it includes `make stress-check`, which rebuilds `STRESS_CARD.json` from the tree and the saved completions under `evidence/stress/` and fails on any difference. It also includes the read-only tau census boundary gate: that check writes nothing and does not rerun the census or inference. `make baselines` rescores the model-free arms and compares them with the committed card. It leaves the card alone when they match and exits non-zero when one drifted. It does not recompute the judge or the trained arm: `artifacts/` is not in the tree, so those two blocks cannot be regenerated from a clone. The hypotheses, the cells, and the stopping rule are in `docs/PRE-REGISTRATION.md`. The conflict is in `docs/ETHICS.md`: the author works on an AI gateway, and no hypothesis calls one.

## Limits

Early protocols use forge-rendered traces; the external protocols use public third-party calls. Transfer to real agent logs is unmeasured.

`docs/COVERAGE.md` lists what this measurement cannot see.

## Published

The code is [github.com/caiotheodoro/proctor](https://github.com/caiotheodoro/proctor); tag `v0.1.0` is historical and behind the current branch. The desk is [caiotheodoro/proctor-desk](https://huggingface.co/datasets/caiotheodoro/proctor-desk). The seed-11 adapter is [caiotheodoro/proctor-qlora-grpo](https://huggingface.co/caiotheodoro/proctor-qlora-grpo). The collection is [Proctor: oracle-priced agent actions](https://huggingface.co/collections/caiotheodoro/proctor-oracle-priced-agent-actions-6ac7cff4a4cc3304ff39f12c).

## License

Apache-2.0.
