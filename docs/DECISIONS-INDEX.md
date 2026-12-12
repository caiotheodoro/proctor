# Decision index

Generated from `docs/DECISIONS.md` by `scripts/decisions_index.py`. Do not edit.

Read the rows oldest first. `corrective` in the final column means the row amends an earlier decision but its text does not name that decision in a machine-readable `Supersedes` line; open the dated entry before relying on it.

| # | Date | Protocol | Decision | Supersedes |
|---|---|---|---|---|
| 1 | 2026-10-06 | 1.0 | Spine before source |  |
| 2 | 2026-10-06 | 1.0 | Protocol frozen at 1.0.0 |  |
| 3 | 2026-10-06 | 1.0 | Model-free arms scored on the test split |  |
| 4 | 2026-10-06 | 1.0 | Judge and trained arm stay unmet |  |
| 5 | 2026-10-06 | 1.0 | Refuter, attacks A1–A10 that can run offline |  |
| 6 | 2026-10-07 | 1.0 | Trained arm scored, H4 withholds a win |  |
| 7 | 2026-10-07 | 1.0 | Judge scored, every completion is a parse miss |  |
| 8 | 2026-10-08 | 1.0 | Publish the desk and the scored adapter |  |
| 9 | 2026-10-08 | 1.0 | Collection is on the Hub |  |
| 10 | 2026-12-01 | 1.0 | Post hoc block: the empty prediction, a lookup arm, and what the interval measures |  |
| 11 | 2026-12-01 | 1.0 | Corrective: gate coverage, oracle argument tests, and the exact comparison | corrective |
| 12 | 2026-12-02 | 1.0 | Completions are the evidence for a model arm; the trainer is pinned and metered |  |
| 13 | 2026-12-02 | 1.0 | Corrective: a manifest counts only for its own seed, the pinned model and the pinned revision | corrective |
| 14 | 2026-12-02 | 1.1 | Protocol 1.1: a stress population, registered beside 1.0 and post hoc to it |  |
| 15 | 2026-12-02 | 1.1 | Protocol 1.1, first result: H5 holds, and a new seed adds nothing to it |  |
| 16 | 2026-12-02 | 1.1 | Protocol 1.1, model arm: H6 not supported and reversed, H7 not supported |  |
| 17 | 2026-12-03 | 1.2 | Protocol 1.2: definitions in the prompt, two tasks a recipe, two models, a control that cannot be degenerate |  |
| 18 | 2026-12-03 | 1.0 | Corrective: two of the four clean stress recipes are rule-flagged, not three | corrective |
| 19 | 2026-12-03 | 1.2 | Protocol 1.2 result: H8 reversed for both models on both profiles; H9 holds for the 7B file and not for the 1.5B file |  |
| 20 | 2026-12-04 | 1.2 | Corrective: the 7B audit verdict of protocol 1.2 does not survive a second method | corrective |
| 21 | 2026-12-04 | 1.3 | Protocol 1.3 frozen: third-party calls, labelled by a published checker |  |
| 22 | 2026-12-04 | 1.3 | Result: protocol 1.3. Rules are wrong on third-party calls, and both models are worse than the rules |  |
| 23 | 2026-12-04 | 1.3 | Corrective: protocol 1.3 dev-chosen readings and split-text overlap are explicit | corrective |
| 24 | 2026-12-04 | 1.0 | Corrective: the 1.3 disagreement is in the verdict sentence and Status row | corrective |
| 25 | 2026-12-05 | 1.4 | Protocol 1.4 frozen: one stronger local reader, two prompts, fixed comparators, prevalence weighting, and a blinded label audit |  |
| 26 | 2026-12-05 | 1.4 | Protocol 1.4 audit deviation: the reader is an agent, not a human |  |
| 27 | 2026-12-05 | 1.4 | Protocol 1.4 checkpoint: the registered VM decode is resumable but not finished |  |
| 28 | 2026-12-05 | 1.4 | Corrective, post hoc: protocol 1.4 provenance enforcement, reconciliation, and blind export | corrective |
| 29 | 2026-12-05 | 1.4 | Protocol 1.4 p13 completion repair: one duplicate row removed after process exit |  |
| 30 | 2026-12-05 | 1.0 | Corrective, post hoc: hosted run 47540116665 is archived but unadmitted | corrective |
| 31 | 2026-12-05 | 1.0 | Corrective, post hoc: the duplicate row does not resolve writer provenance or total effort | corrective |
| 32 | 2026-12-06 | 1.5 | Protocol 1.5 frozen and its fresh frame is built before decode |  |
| 33 | 2026-12-06 | 1.5 | Protocol 1.5 deviation: limited pre-freeze row inspection is disclosed, not erased |  |
| 34 | 2026-12-06 | 1.5 | Protocol 1.5 harness closure before first inference: session-log and dropped-frame bytes are bound too |  |
| 35 | 2026-12-05 | 1.0 | Corrective, post hoc: hosted admission cannot inherit the p13 legacy waiver | corrective |
| 36 | 2026-12-05 | 1.4 | Protocol 1.4 p14 completion and corrected hosted reproduction accounting |  |
| 37 | 2026-12-06 | 1.5 | Protocol 1.5 pre-inference amendment: H16's primary control is same-item only |  |
| 38 | 2026-12-06 | 1.5 | Protocol 1.5 pre-inference binding correction: labelless decode input, clean-tree output, runtime and crash rule |  |
| 39 | 2026-12-06 | 1.5 | Protocol 1.5 pre-outcome clarification: cost continuity, planning units and prevalence transport |  |
| 40 | 2026-12-06 | 1.5 | Protocol 1.5 provenance documentation correction before inference |  |
| 41 | 2026-12-06 | 1.5 | Protocol 1.5 pre-inference strictness correction: foreign artifacts, order resolution, decode-id wording and H16 meaning |  |
| 42 | 2026-12-06 | 1.5 | Protocol 1.5 pre-inference evidence-boundary correction: shared strict admission, canonical timestamps, unambiguous JSON and filesystem types |  |
| 43 | 2026-12-07 | 1.5 | Protocol 1.5 output publication, later demoted; H15 is numerically cost-ratio dependent and H16 is not licensed |  |
| 44 | 2026-12-07 | 1.5 | Corrective, post hoc: protocol 1.5 model outputs are demoted for the batch-thread violation | the immediately preceding protocol-1.5 result-publication entry wherever it… |
| 45 | 2026-12-08 | 1.6 | Protocol 1.6 freeze and stage-0 census status recorded |  |
| 46 | 2026-12-08 | 1.6 | Corrective, post hoc: protocol 1.6 is read-only and no inference proceeds under it | corrective |
| 47 | 2026-12-09 | 1.0 | Corrective, post hoc: the training harness uses the pinned chat template fail-closed | corrective |
| 48 | 2026-12-09 | 1.0 | Corrective, post hoc: SFT labels mask prompt and padding tokens | corrective |
| 49 | 2026-12-09 | 1.0 | Post hoc stakes pricing: gateway operator, dollars, reviewer time, and the one-cent inversion |  |
| 50 | 2026-12-09 | 1.0 | Post hoc engineering gate: `baselines` is compare-only and `card` is the sole writer |  |
| 51 | 2026-12-09 | 1.0 | Documentation restructure substrate: serialization caveat, generated decision index, offline Hub gates |  |
| 52 | 2026-12-09 | 1.0 | Documentation restructure completed offline: protocol details, exact number bindings, trained-loss provenance |  |
| 53 | 2026-12-09 | 1.0 | Tau successor remains open; audit readiness is scaffolding only |  |
| 54 | 2026-12-09 | 1.0 | Corrective, post hoc: external-checker runner execution seam | corrective |
| 55 | 2026-12-09 | 2.0 | Protocol 2.0 pre-freeze spine is an unfrozen implementation seam |  |
| 56 | 2026-12-09 | 2.0 | Corrective, pre-freeze: protocol 2.0 uses the full finite Cartesian structural lattice | the population-boundary paragraph of the immediately preceding protocol-2.0… |
| 57 | 2026-12-09 | 2.0 | Corrective, pre-freeze: protocol 2.0 external manifests are split-specific | corrective |
| 58 | 2026-12-09 | 1.0 | Engineering, post hoc: shared external scorer refactor and bounded mypy exception |  |
| 59 | 2026-12-09 | 1.0 | Integration, post hoc: shared external scorer union with the post-#30 spine |  |
| 60 | 2026-12-09 | 1.5 | Corrective, post hoc: protocol 1.5 frozen frame clusters are off-unit | corrective |
| 61 | 2026-12-09 | 2.0 | Pre-freeze: protocol 2.0 population and compute-envelope audit |  |
| 62 | 2026-12-10 | 1.0 | Corrective, post hoc: warning-invariant external parsing, Modal key shapes, and reproduction ledger | corrective |
| 63 | 2026-12-10 | 1.0 | Post hoc: external-evidence dependence and checker-label-noise sensitivity artifact |  |
| 64 | 2026-12-10 | 1.0 | Engineering, pre-live-check: pinned Hub readback client |  |
| 65 | 2026-12-10 | 2.0 | Pre-freeze: fixture-only protocol 2.0 external-arm ingestion and H21 harness |  |
| 66 | 2026-12-10 | 1.4 | Protocol 1.4 human audit timing deviation |  |
| 67 | 2026-12-11 | 1.0 | Documentation integration: history ordering, dataset card-only publishing, stranger-readable index |  |
| 68 | 2026-12-11 | 2.0 | Protocol 2.0 pre-freeze governance reset: comparator evidence admission is a type-exact algebra |  |
| 69 | 2026-12-12 | 2.0 | Corrective, pre-freeze: protocol 2.0 machinery is type-exact and leaves pilot power unresolved | corrective |
| 70 | 2026-12-12 | 1.0 | Corrective, pre-implementation: strict evidence admission is one canonical algebra | the unimplemented evidence-admission boundary for protocol 1.1/1.2 builder and… |
| 71 | 2026-12-12 | 1.0 | Corrective, pre-implementation: exact evidence containers complete strict admission | the incomplete exact-container application of the immediately preceding… |
