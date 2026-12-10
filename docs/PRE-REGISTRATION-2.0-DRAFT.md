# Protocol 2.0 parameterized pre-registration draft

**Status: unfrozen draft input.** This file is not the freeze. It exists so the parameterized registration can be reviewed before pilot-derived values exist. Nothing in it is a measured protocol-2.0 outcome.

## Revision and freeze rule

The freeze must be a commit touching only `docs/PRE-REGISTRATION-2.0.md` and `docs/DECISIONS.md`, tagged `protocol-2.0-freeze`, before any eval row, eval prediction or eval completion exists. This draft is not that file.

## Question

Does a detector trained on some trace shapes cut the gateway operator's expected cost of wrong calls below the strongest no-model arm, on trace shapes it never saw?

## Population and splits

Structural plans carry `shape_key` values hashed into train/dev/eval at 0.60/0.15/0.25 with salt `proctor-2.0`. Keys with injected descriptions are assigned by the hash of their injected text. Rows per key: train 4, dev 2, eval 4. Train data seed 20207; dev data seed 20777. Eval seed is derived from the 40-hex freeze commit. Eval generation refuses while `P20_FREEZE_COMMIT` is unset. The lattice is the full Cartesian product of the finite registered structural choice sets, capped only by the registered rule that at most two of insertion, schema break and injection are active in one plan. Insertion choices are concrete unlicensed `(tool, position)` pairs; schema breaks are concrete valid `(call, argument, kind)` triples; injections are concrete `(tool, sentence)` pairs. No concrete choice is rotated from a plan number. Type conversions apply to arguments of the type named by the conversion, missing-key breaks apply to required arguments, and `extra_key` uses the one registered out-of-schema key `unexpected_p20`; without that explicit finite bound the extra-key string domain would be unlimited and no finite lattice would exist.

The current population and compute envelope are not asserted from this prose. They are measured in `PROTOCOL20_POPULATION_AUDIT.json`: `lattice`, `splits`, `structural_mix`, `feature_duplication`, `dev_population_scan`, `money_surface_dev`, `compute_envelope` and `eval_boundary` are the fields to cite. That artifact is pre-freeze design evidence; its row scan is dev-only, its money surface is synthetic-population evidence under declared assumptions rather than realistic deployment cost evidence, and it is not a protocol-2.0 outcome. `eval_boundary.population_resolution` and the maintainer-selected population-size/compute ceiling are unmet. A redesign decision must update the audit, its regression constants, and the dated decision entry in one commit before any affected outcome is inspected.

## Arms

Registered floors: `flag_nothing`, `flag_everything`, `schema_only`, `surface_rules`, `prompt_fields`, `train_lookup`, and `train_nearest`. `definition_rules` and `oracle_ceiling` are ceilings, never floors. External comparators are `ext_bfcl_ast`, `ext_protectai_desc`, and their deduplicated union `ext_stack`, subject to the separate external-asset blocker.

## Hypotheses

H20, primary, two tests: for each profile, the minimum benefit over every registered floor is positive, with the minimum recomputed inside every cluster-bootstrap resample. The benefit must also exceed the sample standard deviation of per-seed benefits across seeds 11, 22, 33 and 44. H21, secondary, compares the trained detector with `ext_stack`.

## Statistics

Unit: eval `shape_key` cluster. Cluster loss is the mean over rows. Percentile cluster bootstrap, 10,000 resamples, `random.Random(20011)`, 95%. One-sided bootstrap `p = (1 + #{b ≤ 0}) / (1 + B)`. Holm over the two H20 tests at family-wise α 0.05.

## Power inputs to fill only from the dev pilot

The pre-pilot proxy backed out of `STRESS12_CARD.json` uses σ_audit 14.8857 and σ_enforce 19.3361. Required clusters at δ 2/3/4/5/6 are 435/194/109/70/49 for audit and 734/327/184/118/82 for enforce. These are proxy planning values, not pilot measurements.

Required fields before freeze: `power.delta`, `power.sigma`, `power.n_required`, `power.mdd_at_E`, grammar eval-key count, pilot admission, external dev prediction hashes, cost-input hash, audit registration, population resolution, and the maintainer-selected population-size/compute ceiling. They are unmet now and must not be guessed. The measured current envelope is the artifact field set named above, not an admission that the current population may be frozen unchanged.

## Training and audit inputs

The existing corrected chat serialization and completion-only label masking are preserved. A 2.0 manifest must bind population, model seed, chat-template contract, recipe, task-id order and completion hash. The seed-11 dev pilot is the only recipe-selection evidence. The audit requires two independent human readers after eval cases exist; agent-authored labels never count.

## Money profile

The money estimand is the gateway-operator dollar/hour cost surface defined by the stakes branch. The freeze must copy the SHA-256 of evidence/cost_inputs.json; this isolated branch does not invent that integration hash.

## Stopping and exclusions

One decode of eval per seed. No rerun of a seed whose output was seen. An interrupted seed is resumed or marked unmet, never replaced. Four admitted seeds or no H20 claim. An unparseable completion is an empty prediction.

## Non-claims

No protocol-2.0 accuracy, cost saving, floor separation, transfer to real agent logs, human agreement, external-checker comparison or model quality claim exists before the registered evidence exists. Dev floors and pilot diagnostics are inputs to the design, not headline outcomes.
