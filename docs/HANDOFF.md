# Handoff

Resume point for a fresh session. Update the state table at the end of a session. Do not report effort as elapsed time.

## State

| Item | State |
|---|---|
| Doc spine | committed |
| Pre-registration | `1.0.0` through `1.6.0` frozen; 1.5 has no registered H15/H16 model-arm evidence after the batch-thread demotion, and its registered human audit is unmet; 1.6 is read-only after the post-hoc duplicate-unit review |
| `schema/` | committed; read-only |
| Generator, oracle, score, schema arm, judge client | committed; `make validate` is the gate |
| H1–H3 | scored; all three hold. Figures in `MEASUREMENT_CARD.json` |
| H4 | scored. Enforce loss 2.86 on seeds 11, 22, 33, and 44. Standard deviation 0.0. Gap above `schema_only` is 0.14. Not a win |
| Judge | scored on test. Pinned model, override false. 252 parse misses. Enforce 2.86, audit 14.29 |
| Trained arm | four `qlora-grpo` manifests, each with float `test_enforce_loss` 2.857142857142857. Seed 999 excluded |
| Seed 999 | untouched test split |
| Post hoc block | `results.post_hoc` in the card, written by `make posthoc`, checked by `make baselines`. `flag_nothing` beats `flag_everything` on both profiles; judge and trained arm equal `flag_nothing`. Decision entry 2026-12-01 |
| Model-arm artifacts | the judge predictions and the four training manifests are not in the tree and not on the Hub; the Hub holds the seed-11 adapter weights only. `h4` and `judge` cannot be regenerated from a clone; `make baselines` and `make card` will not drop them |
| Model-arm harness | completions saved per task and rescored by the card code; trainer split into `fit` and `decode`, pinned and metered. A manifest counts only for its own seed, the pinned model and the pinned revision. SFT/GRPO/decode chat serialization is corrected and fail-closed in the harness. Not run on a GPU. Decision entries 2026-12-02 and 2026-12-09 |
| Protocol 1.2 | `docs/PRE-REGISTRATION-1.2.md` frozen; both model arms decoded and committed under `evidence/stress12/`; H8 and H9 scored in `STRESS12_CARD.json`; `make stress12-check` is in `make validate`. Decision entries 2026-12-03 |
| Second readings of 1.2 | `STRESS12_SENSITIVITY.json`, post hoc; the 7B audit verdict reads as not separated. Decision entry 2026-12-04 |
| Protocol 1.3 | `docs/PRE-REGISTRATION-1.3.md` frozen at `6b4b988`; evaluation split built after it; both arms decoded by hosted run 47245187600 and committed under `evidence/external13/eval`; second-host folders beside them; H10 to H12 scored in `EXTERNAL13_CARD.json`; `make external13-check` is in `make validate`. Decision entries 2026-12-04 |
| Protocol 1.4 | `docs/PRE-REGISTRATION-1.4.md` frozen before the 14B evaluation decode; audit cases and agent-generated labels committed under a dated human-reader deviation; both registered VM prompt arms are complete and scored in `EXTERNAL14_CARD.json`; strict hosted reproduction agreement is descriptive; the registered human audit remains unmet. Decision entries 2026-12-05 |
| Protocol 1.5 | `docs/PRE-REGISTRATION-1.5.md` frozen before frame construction; fresh BFCL v4 live frame, labelless decode task list and two completed output sets committed under `evidence/external15/eval/`; the outputs are demoted to post-hoc descriptive non-registered evidence because generation used `n_threads=3` while omitted `n_threads_batch` fell through to 8 batch/prompt-processing threads. `EXTERNAL15_CARD.json` descriptively scores 536 paired tasks in 268 clusters under the off-unit frozen cluster assignment and a 149-cluster same-item H16 primary subset without licensing registered H15/H16 evidence; `evidence/external15/unit_audit.json` discloses the unit mismatch and no corrected outcome exists. Descriptively, H15 is cost-ratio dependent: 8 of 24 comparisons carry the label supported, 10 reversed and 6 not separated. H16 sign tests are positive, but `rules_literal` signed-pair excess 56 exceeds p13's 44 and p14's 35, so the reader-reads-call claim is not licensed. The registered human audit remains unmet. Decision entries 2026-12-06 and 2026-12-07, including the corrective demotion |
| Stakes pricing | `docs/STAKES.md`, `evidence/cost_inputs.json` and generated `evidence/costs.json` committed; protocol-1.0 figures are post hoc and expose the one-cent stake inversion; `make costs-check` is in `make validate` |
| Protocol 2.0 pre-freeze spine | `docs/PRE-REGISTRATION-2.0-DRAFT.md` is an unfrozen parameterized draft. Train/dev generation, split-key leak probe, scorer statistics, admission fixtures and cloud population plumbing exist as code. `PROTOCOL20_POPULATION_AUDIT.json` is committed pre-freeze design evidence for the current population, dev prevalence, synthetic money surface, nearest-floor feature overlap and compute envelope; it is not an outcome and does not resolve the population. `P20_FREEZE_COMMIT` is unset, no eval row exists, no GPU/model run happened, no pilot values exist, and `PROTOCOL20_CARD.json` is unmet. A fixture-only external-arm ingestion/H21 harness exists in code and stays unmet for real evidence while prediction files are absent. External predictions, cost-input integration, population resolution, compute-ceiling admission and human audit registration remain integration inputs |
| Protocol 1.6 | `docs/PRE-REGISTRATION-1.6.md` frozen before outcome inspection; the stage-0 aggregate census artifact is committed as `evidence/external16/FEASIBILITY.json` with verdict `FEASIBLE`. That means only that the frozen design passed its implementation feasibility gate; it is not model or wrongness evidence. A post-hoc corrective review identified canonical task-content duplication in the frozen retail asset, so the frozen cluster unit and powered-sample arithmetic are not valid as written. The lane is held read-only: no adapter frame, decode tasks, completions, comparator output, confusion table, or `EXTERNAL16_CARD.json` is admitted. `make external16-check` is in `make validate` and enforces the frozen byte hashes, exact two-file evidence surface and aggregate-only artifact shape without rerunning the census or inference. Decision entries 2026-12-08 |

## Next

Protocols 1.0 to 1.4 are scored and published. Protocol 1.5 has only demoted post-hoc descriptive model outputs on an off-unit frozen cluster assignment: the thread-configuration violation consumed the one frozen decode, so there is no registered H15/H16 model-arm evidence and no silent rerun is permitted. Protocol 1.4's registered human audit is still unmet, and protocol 1.5 has blinded audit cases but no audit labels, so its registered human audit is also unmet. Do not rerun, tune or substitute protocol-1.5 inference. Protocol 1.6 is not an active measurement lane: its `FEASIBLE` stage-0 census is feasibility evidence only, the post-hoc duplicate-unit review invalidates the frozen unit/power arithmetic as written, and the read-only gate is part of `make validate`. Do not implement, decode, tune or substitute protocol-1.6 inference. Any tau successor requires a separate pre-registered protocol before outcome use. The next registered evidence is human audit labelling or a new pre-registered protocol. **Open:** registered human audits for 1.4 and 1.5; trigger: a human reader commits the corresponding label file. **Open:** a tau successor; trigger: a frozen `docs/PRE-REGISTRATION-1.7.md` resolving the duplicate-unit finding with its own power section. the adversarial verification and corrective demotion of the protocol-1.5 publication are review facts, not model evidence.

The harness now saves raw completions and both parse counts per seed, and the card refuses a model-arm number that does not recompute from them. The next model run has to be read against `flag_nothing` and `train_lookup`, not against `flag_everything`. Run `probe`, then one seed with `--split dev`, and read `effort` in its manifest before paying for the other three. The former raw-concatenation SFT/GRPO mismatch is corrected in `model/proctor_model/train.py`: SFT, GRPO and decode use the same pinned chat serialization, fixed template/token-id probes fail closed before training libraries are imported, tokenization adds no special tokens outside the rendered template, and SFT refuses silent truncation of the assistant target. SFT labels now mask padding and every token through the serialized generation prompt. No model has been run under the corrected serialization and label masking.

## What not to do

- Do not edit `docs/PRE-REGISTRATION.md` after the freeze commit.
- Do not train on the `test` split or on data seed 999.
- Do not quote a trained-arm margin from one seed.
- Do not repair a judge completion that failed to parse.
- Do not put a key, a customer trace, or a tenant id in the tree.
- Do not start two writers on one directory.
- Do not re-type `artifacts/judge/test.json` or a training manifest from the card.
- Do not quote a post hoc figure without the words post hoc.
- Do not report a proxy backend as `qlora-grpo`.
- Do not attach a model-arm number that has no completions file behind it.
- Do not decode a second seed, a changed prompt, or another model file under protocol 1.2. That is a new protocol and a decision entry.
- Do not treat protocol 1.6 `FEASIBLE` as model, discrimination, wrongness, cost, or transfer evidence.
- Do not implement or decode protocol 1.6, and do not edit its frozen protocol or two stage-0 evidence files. A tau successor is a new pre-registration.

## Planned paths

A backticked path under one of these prefixes may appear in the docs before the file exists. Delete a prefix once the tree contains that directory and the docs only name files that are real.

Every package directory is in the tree, so those prefixes are gone and `make check-paths` checks them. `artifacts/` stays: it is gitignored run output, never committed, and the docs name files under it.

planned: `artifacts/`, `docs/PRE-REGISTRATION-1.7.md`, `evidence/external14/audit/human_labels.jsonl`, `evidence/external15/audit/labels.jsonl`, `PROTOCOL20_CARD.json`, `docs/PRE-REGISTRATION-2.0.md`

planned: `evidence/protocol20/`

**Open:** live Hub serialization-caveat correction and readback. Trigger: the owner pushes `--only model-card` and `--only dataset-card`, then runs `make publish-check` with the proper token and records the real exit status. The repository renders caveated card text offline; no unattended lane may upload it.

**Open:** protocol 2.0 population resolution, the maintainer-selected population-size/compute ceiling, pilot values, external dev predictions, cost-input integration, the freeze commit, four admitted model seeds and the two-reader audit are unmet. The trigger is the ordered owner/GPU/external/human sequence named in `docs/PRE-REGISTRATION-2.0-DRAFT.md`, read with the measured current envelope in `PROTOCOL20_POPULATION_AUDIT.json`; none may be fabricated or filled before its evidence exists. For protocols already scored, **Open:** nothing in the protocol. H4 and the judge loss are in `MEASUREMENT_CARD.json`. The frozen pre-registration still names the triggers; it is not edited.
