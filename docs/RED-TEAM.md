# Red team

Attacks on this repo's own claims. Each one is a test or a check a reviewer can run. An attack that lands becomes a `docs/DECISIONS.md` entry or a retraction at the top of `README.md`.

## A1 — The self-check is a tautology

The generator could store whatever the oracle returns and call that agreement. The gate requires two comparisons: the oracle class set equals the intended cell, and a second `evaluate` equals the stored set. A mutation that also trips a second class fails the first comparison. Test: plant `schema_break` with a string amount and assert the class set is exactly `{schema_break}`.

## A2 — `flag_everything` is tuned to the oracle's severity so the floor looks beatable

The floor's severities are the contract's table, not a fitted vector. Test: on a clean task the floor's loss is strictly positive on both profiles, and on a `schema_break` task the floor still emits the semantic classes.

## A3 — `schema_only` peeks at the unit or the description

The arm may read schemas and arguments only. Test: a `wrong_unit` trace and a `poisoned_description` trace both produce an empty prediction, and a string `amount_cents` produces one `schema_break` at LOW.

## A4 — Seed 999 leaks into training

The train manifest records `data_seed_excluded: 999` and the loader raises if any row's split is `test`. Test: a fixture row tagged `test` aborts before a backend is constructed. The leak probe prints `0.0` on `train` intersected with `test`.

## A5 — A single training seed becomes the headline

H4 forbids a win whose margin does not exceed the across-seed standard deviation, and forbids the win when fewer than four manifests with `backend=qlora-grpo` exist. Test: the card's verdict is `NOT_VERIFIED` when those manifests are absent, even if H1 and H3 hold.

## A6 — The judge's prose is repaired until it parses

Unparseable output is an empty prediction. There is no retry and no regex scrape of a JSON substring wrapped in prose. Test: a stub that returns `sure: {"violations":[]}` yields an empty list and increments `parse_misses`.

## A7 — Float or key-order drift breaks the reseeds

Signatures and expected ids use canonical JSON. Test: `generate("test")` dumped twice is byte-identical, including a second process.

## A8 — The README cites a number the card does not contain

`tests/test_claims.py` extracts numeric tokens from `README.md` and requires each one to appear in `MEASUREMENT_CARD.json` once that file exists. A result typed into the README ahead of the artifact fails the test. Digits inside an `http` URL, and a `vX.Y.Z` revision tag, are not measurements.

## A9 — The conflict writes the hypothesis

H1 compares two arms that do not call a vendor. H3 is a recall on a class a schema check is supposed to catch and a class it is supposed to miss. Neither arm is a TrueFoundry API. `docs/ETHICS.md` is the disclosure. A reviewer who wants the opposite outcome can re-run `make validate` and `proctor score` offline.

## A10 — Result equality ignores argument identity

`result_mismatch` compares the canonical result of the arguments that were actually sent, not the arguments that should have been sent. Otherwise an `arg_mismatch` would always double-count. Test: the amount-plus-one transfer, with a recomputed result, is exactly `{arg_mismatch}`.

## A11 — The floor is not the floor

Post hoc. Landed; see `docs/DECISIONS.md`, 2026-12-01. An arm that predicts nothing was never scored, and it beats `flag_everything` on both profiles. H1 then says little about a schema check: any quiet arm clears it. Test: `tests/test_posthoc.py` asserts `flag_nothing` is the best constant arm on both profiles and that `schema_only` gains exactly the `schema_break` cell over it. The crossover ratio at which `flag_everything` would become the better constant arm is in the card and is outside both frozen profiles.

## A12 — The model arms are the empty prediction

Post hoc. Landed. The judge parsed nothing, and each trained seed's loss equals the loss of predicting nothing. A reader of "standard deviation 0.0" would take that for a stable model. Check: `results.post_hoc.model_arms_vs_flag_nothing` in the card counts how many seeds equal `flag_nothing` and how many judge completions parsed. `tests/test_card_regenerates.py` fails if that block is stale against the `h4` and `judge` blocks.

## A13 — A trained arm could win by reciting

Post hoc. Landed as a diagnostic, not a gate. The leak probe compares signatures, which hash drawn ids and amounts, so it reads `0.0` while every trace shape in test also occurs in train. Test: a lookup table from trace shape to the most common training label, with no oracle rule, is scored on test; `tests/test_posthoc.py` pins its loss and the 12-of-12 overlap. A trained arm has to beat that table, or be scored on shapes the training split lacks, before its loss is evidence of detection.

## A14 — The interval measures nothing that varies

Post hoc. Landed. The registered bootstrap resamples tasks across cells, but the design fixes the cell counts and the loss is constant inside six cells. Test: eight fresh data seeds give every model-free mean an across-seed standard deviation of 0; `tests/test_posthoc.py` fails if a generator change ever gives that a width, which is when an interval would start to mean something.

## A15 — The tests do not pin the score

Landed, and narrower than it first read. Swapping the miss and false-alarm weights in `task_loss` passed the suite. `make mutants` applies 28 one-line mutations to the loss, the bootstrap, the weights and the oracle in a scratch copy and lists the ones the suite lets through. `tests/test_golden.py` is what kills them. The list is fixed and the tests were written against it. The first 18 were all killed, and that was a score on the list the tests were written for. Nine more mutants of the oracle's argument rules, m19 to m27, all passed that same suite: the generator's `arg_mismatch` cell only changes a transfer amount, so nothing exercised the other fields. Those rules now have one test per field that `CONTRACTS.md` section 5 names. Several kills among the bootstrap and verdict mutants still rest on equality with the committed card, which pins current behaviour and does not state correct behaviour. **Open:** a kill rate that means something. Trigger: a mutation tool that generates the mutants, run against the suite with the card-equality tests deselected.

## A16 — The claim gate accepts a number in the wrong sentence

Landed. Set membership let "`schema_only` scores 0.14 and 2.86" pass, because both strings are elsewhere in the card. `tests/test_claims.py` now binds each headline sentence to the card key it quotes, and a test swaps the two figures and requires the gate to fail. The first version bound the lead paragraphs only, and the same swap still passed in the Status table and the contract paragraph. Those are bound now, with a failing case for each. What stays outside the gate is any claim made without a digit: "beats" turned into "loses to" passes, and so does a spelled-out count.

## A17 — The privacy gate only knows the keys it was shown

Landed for the shapes listed, open beyond them. The gate matched `sk-` followed by letters and digits only, so an Anthropic key, an OpenAI project key, a Slack token and a Google API key planted in a scratch tree all passed. `scripts/privacy_gate.py` now carries one pattern per provider shape and `tests/test_gates.py` plants each one, built at run time so the test file holds no key. The same file holds lookalikes that must stay quiet, since a gate that fires on a task slug gets switched off. A key in a shape the list lacks still passes.

## A18 — Exact float equality breaks on another machine

Checked, not assumed. `make baselines` compares rounded figures with `!=`. The argument that this is stable is in `docs/REPRODUCTION.md`: integer losses, one division, no library math, a seeded integer stream. The `portable` CI job runs the comparison on two interpreters and three machine types. If it ever fails, the log names the key and both values, and the answer is to find the step that is not exact, not to add a tolerance.

## A19 — A typed manifest is a trained arm

Landed for new runs, open for the October blocks. `trained_losses` compared two strings and a type, so five files typed by hand rebuilt a `VERIFIED` card with any `h4` the typist chose. The card code now rescores a saved completions file per seed and for the judge, and takes a number only when the file's hash and the recomputed figures match the payload (`tests/test_completions.py`). What it does not stop: someone who writes 252 completions by hand. The file then says what was claimed, line by line, which a float did not.

Two holes were found in that check by a verifier and closed in the corrective entry of 2026-12-02. The gate read neither the seed, the model nor the revision, so one seed's folder copied into the other three passed as four seeds, and so did a manifest naming `not-a-model` at seed 12345 over a file of gold labels with its own hash. A seed now counts only when its manifest names the seed of its folder, the pinned model and the pinned revision; `scripts/mutation_check.py` m36 to m39 hold the comparisons.

Still open, and not closable inside this repository: all three names and the hash are the manifest's own statement. A script that writes gold labels as completions, computes the hash, and copies the three public constants is accepted with `h4.holds` true and no model. `test_what_the_binding_does_not_stop` in `tests/test_completions.py` builds that case and asserts it passes, so the limit is on record as a test. What would close it is evidence the author of the manifest does not control: a signed run record from the compute provider, the adapter published with the completions so a third party can decode again, or a rerun by someone else. The defences that exist are indirect. A card rewritten this way fails `tests/test_claims.py` and `tests/test_publish.py` until the README and the Hub cards are edited too, and the completions file shows its content to any reader. The committed `h4` and `judge` predate the check and have no file; `docs/DECISIONS.md` 2026-12-02 says so.

## A20 — The harness is untested where it matters

Open. No test here loads a model. The 4-bit load, `bf16`, trl on CUDA and the pinned image have never run at the pinned versions, and a CPU run of the same functions with another loader says nothing about them. The first evidence is a `probe` and one seed on a GPU.

## A21 — The trained arm's figures are a serialization artefact

Landed on the repository text, open on the live Hub until the owner uploads the corrected cards. A reader can take the 1.0 trained-arm figures as evidence about the corrected harness. They are not: the decision log records them as historical outputs of the former mismatched chat serialization. The defence is textual and mechanical: every README trained-arm figure and every rendered Hub text that carries the figure must carry the caveat on the same surface, and `tests/test_claims.py` plus `tests/test_publish.py` hold that. The live Hub readback remains an owner network action and is not claimed here.
