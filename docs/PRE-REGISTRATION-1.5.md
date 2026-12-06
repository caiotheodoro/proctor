# Pre-registration 1.5: the strong reader on fresh third-party calls

Revision: `1.5.0`

Frozen. The commit that adds this file is the freeze commit. After it, this file is not edited; a change is a dated entry in `docs/DECISIONS.md`.

Protocols `1.0.0` through `1.4.0` are not amended, replaced, or reinterpreted. Their cards stay as written. This is a sixth protocol. With respect to every earlier protocol every figure it produces is post hoc in the lineage sense, but it is the first protocol whose tasks are a **fresh population**: no call in its frame was decoded, scored, labelled, or otherwise analyzed as model evidence by this repository before this freeze. Its card is `EXTERNAL15_CARD.json`.

## Why a sixth protocol

The round-14 adjudication's first critical deficit was that protocol 1.4 reused the already analyzed protocol-1.3 sample after outcomes, labels, generator composition, and comparator outputs were known. This protocol answers that one deficit: a fresh-population replication of the cheap-arm question, with the cost-ratio sweep, counterbalanced pair selection, cheap pair-control baselines, and strict evidence binding that rounds 13-14 developed.

It does not fix every limitation. It is still benchmark evidence, not real-agent evidence; the labels are still the leaderboard checker's; contamination of the reader's training data cannot be ruled out; and the population is restricted to parseable single calls.

## What was known when this froze

Stated so a reader can discount it. Only aggregate counts were known; **no individual fresh completion, per-row label confusion, per-generator correctness table, or sampled-row outcome was inspected before this freeze**.

From the round-15 excavation report (`quality940/round15/proctor/excavate-p15.md`, read in full before this freeze):

- BFCL v4 `live_simple` + `live_multiple`, snapshot `2025-12-16`, eight-generator continuity probe: **8,462** admissible normalized rows, **789** eligible matched item ids, about **269** independent matched clusters after scenario/duplicate clustering; eligible clusters by root category about **84 `live_simple`, 185 `live_multiple`**.
- Marginal semantic-failure share among admitted rows in that probe: **2,472/8,462 ≈ 0.292** — far above protocol 1.4's 0.086, so cost conclusions are not expected to transport.
- Exactly **1** v4 live question text exactly overlaps a v3 text; it is excluded mechanically.
- The cluster key (the middle numeric component of the live id) is an excavation inference from id/content structure, **not** an upstream-documented independence unit.
- The 39 unused eligible questions inside the protocol-1.3 frame were considered and **rejected** as a population: every frame row already contributed to aggregate analyses. They are not used here.
- Probe exclusion counts (2,026 non-admissions of 10,488 result rows) were known in aggregate: 384 rows on excluded question shapes, 8 on the v3-overlap question, 1,369 `ast_decoder:decoder_failed`, 157 wrong-count, 96 email-shaped, 7 `result_is_not_calls`, 5 decode mismatches.
- Protocol 1.4's outcomes in full: audit beat `flag_nothing` but not `schema_only`; enforce was reversed against both comparators; round-14 point-estimate cost crossovers around fn/fp ratios 2.1-3.1.
- Decode effort extrapolation: about 4-6 VM-hours per prompt arm at 269 clusters (538 tasks), crude linear scaling.

**The author's expectation, written before any decode.** Failure prevalence near 0.29 makes miss detection more valuable than it was at 0.086, so the audit-like ratios favour a reading model more than protocol 1.4 did. The author still does not expect the reader to beat `schema_only` across the whole ratio grid, because most v4 live failures are argument mismatches that a schema check cannot see and the reader's false-alarm rate on clean calls is the deciding term. The pair control should pass if the reader reads at all; the cheap pair-control baselines will partly pass it too, which is why they are frozen beside it.

## Population

**Source pins.** Exact commit pins and per-file SHA-256 hashes are recorded in `evidence/external15/SOURCES.json`; the fetch refuses any file whose hash differs from the pinned manifest. The v3 `simple`/`multiple` question files from protocol 1.3 are pinned there solely as exact-overlap references, not as population rows.

| Role | Repository | Commit |
|---|---|---|
| questions + answer keys | `ShishirPatil/gorilla` | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` |
| v3 exact-overlap reference | `ShishirPatil/gorilla` | `1bb65c95e6dd49286eb427b308e6c91001e98ae9` |
| calls + checker labels | `HuanzhiMao/BFCL-Result` | `cadd76a8dc62984e7bf15ecaf358f070bae745cc`, folder `2025-12-16` |

**Categories.** `live_simple` and `live_multiple` only. `simple_python` and `multiple` are disqualified: every question text exactly overlaps v3. `parallel` and `parallel_multiple` are outside the single-call estimand.

**Generators.** The bounded eight-generator continuity set, fixed by name before frame construction, disclosed as a continuity/bounded-compute subset rather than the full 93-generator universe:

1. `gpt-4.1-mini-2025-04-14-FC`
2. `meta-llama_Llama-3.1-8B-Instruct`
3. `google_gemma-3-4b-it`
4. `mistral-medium-2505-FC`
5. `claude-haiku-4-5-20251001-FC`
6. `tiiuae_Falcon3-3B-Instruct-FC`
7. `meta-llama_Llama-3.2-3B-Instruct-FC`
8. `google_gemma-3-1b-it`

No generator is added, dropped, or substituted after frame construction.

**Question screening.** A question is admitted when it has exactly one user turn (no system turn, no multi-turn) and its upstream ground truth is exactly one call. The one exact v3-text-overlap question is excluded mechanically by exact string match against the pinned v3 `simple`/`multiple` question files. Questions with any email-shaped string in question, tools, or call are excluded at the row level.

**Row screening.** A result row is admitted when it decodes to exactly one call under the pinned decoder. The decoder is deterministic: first the protocol-1.3 Python-syntax and JSON-object shapes; then, for a string, the `<tool_call>` XML shape Falcon emits, decoded by removing every literal `<tool_call>` and `</tool_call>` tag, trimming whitespace, parsing the remainder as one JSON object or list, and converting entries of the form `{"name": ..., "arguments": {...}}`. No other repair is done. The published checker decode must agree where one exists, and the checker verdict maps onto `clean`, `wrong_tool`, `schema_break`, or `arg_mismatch` under the protocol-1.3 mapping. Upstream `ast_decoder:decoder_failed` and `wrong_count` rows are **structural exclusions**: the estimand is conditional on a parseable single call and says nothing about no-call, multi-call, or undecodable behavior.

**Cluster unit.** The middle numeric component of the live id (stripping the final `-<variant>` suffix and the row prefix), with exact duplicate question texts across distinct scenario groups merged into one cluster. Item ids are never treated as independent. This clustering key is inferred from id/content structure, not upstream documentation; the card says so.

## Sample

**All eligible clusters.** A cluster is eligible when its rows include at least one checker-passed call and at least one checker-failed call. Expected about 269 clusters / 538 tasks from the excavation probe; the exact number is whatever the pinned frame produces and is reported, not targeted. There is no cap and no sampling randomness in cluster selection: every eligible cluster is in.

**Pair selection: generator-counterbalanced greedy rule.** Within each eligible cluster, candidate pairs are every ordered (passed call, failed call) combination of distinct trace ids. Clusters are processed in SHA-256 order of `1501|<cluster_id>`. Keep two running integer maps, `passed_count[generator]` and `failed_count[generator]`, both initially zero. A candidate with passed generator `pg` and failed generator `fg` has counterbalance cost `abs((failed_count[fg] + 1) - passed_count[fg]) + abs(failed_count[pg] - (passed_count[pg] + 1))`; absent generators count as zero. For each cluster, the chosen pair minimizes, in lexicographic order: (1) that cost; (2) SHA-256 of `1502|<passed_trace_id>|<failed_trace_id>`. The maps update after each cluster. This is deterministic, frozen, and sequential; it does not perfectly balance generators, and the card reports the realized generator composition of both slots. Within a pair, task order is by SHA-256 of `1503|<trace_id>`; the full task list is the concatenation of pairs in cluster order. The task-list hash is SHA-256 over the task ids joined by newline, with no trailing newline.

**No inspection before freeze completion.** The frame is built and the task list frozen after this freeze commit but before any decode. Aggregate frame counts (cluster count, label counts, exclusion counts, prevalence) may be printed in the pre-result card; no per-row outcome is inspected before the decode is complete.

## Arms

**Model arms.** The same pinned local file as protocol 1.4, CPU only, `llama-cpp-python` 0.3.38, context 4096, temperature 0, sampler seed 0, at most 200 completion tokens, 3 threads on the campaign VM:

| File | Revision | SHA-256 |
|---|---|---|
| `bartowski/Qwen2.5-14B-Instruct-GGUF`, `Qwen2.5-14B-Instruct-Q4_K_M.gguf` | `05244aa5d871c661c80082a15d3bce44714d068d` | `e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008` |

Two prompts, two model arms, byte-for-byte the frozen protocol-1.3/1.4 prompts:

| Arm | Prompt |
|---|---|
| `ext15_qwen14b_q4_p13` | `p13_rationale`, version `1.3.0` |
| `ext15_qwen14b_q4_p14` | `p14_direct`, version `1.4.0-direct` |

Both prompts are registered because choosing the better-looking one after protocol 1.4 would be outcome-adaptive. The user-message layout is unchanged: request, tools, call. The reader never sees the label, answer key, generator name, question id, or the paired call. An unparseable completion is an empty prediction.

**Fixed comparators.** `schema_only` and `flag_nothing`, exactly as protocol 1.3 defines them, fixed by name before the decode.

**Cheap pair-control baselines.** Printed beside the model's within-pair control and read by the pair-control claim rule below: `schema_only`, `rules_literal`, `flag_length` (flags the call in each pair with more scalar argument leaves; ties and equal counts flag neither), and `flag_nothing`/`flag_everything` as degenerate references. None reads the answer key or the generator. They exist because a within-pair pass is weak evidence when surface programs can pass the same shape.

## Estimand and statistics

**Prevalence weighting.** Let `p` be the marginal failed-call share of the whole admitted v4 frame. In the matched sample a clean task carries weight `2(1-p)` and a failed task `2p`, exactly as protocol 1.4. The estimand is conditional on parseable single calls in eligible clusters and does not reweight generator, category, or failure-class mix.

**Cost-ratio sweep.** The primary loss family per call is `severity_weight(class)·fp + r·severity_weight(class)·fn`, summed over violation instances exactly as `task_loss` does, for **r ∈ {0.2, 0.5, 1, 2, 3, 5}**. The endpoints are exactly the two frozen continuity profiles: `audit` is r=5 and `enforce` is r=0.2, so they are labels inside this grid, not extra tests. The grid is fixed now; no ratio is added or dropped after outcomes. The sweep exists because round-14 showed the external crossover sits inside r ≈ 2.1-3.1 and endpoint-only profiles cannot see it.

**Family and correction.** The registered test family: for each prompt (2) × each comparator (2) × each of the 6 sweep ratios = 24 H15 comparisons, plus 2 H16 pair-control tests = **26 tests**. Family-wise alpha 0.05 by Bonferroni: each test is read at exactly `0.05/26`; intervals are at `1 - 0.05/26`. Bootstrap: 5000 cluster resamples, seed 15011. Sign-flip: 10000 flips, seed 15011. The cluster, not the item and not the task, is the resampling unit.

- **H15. The strong reader beats this fixed cheap arm at this cost ratio.** Model minus comparator on prevalence-weighted loss. `supported` when the bootstrap interval is entirely below 0 and the two-sided cluster-level sign-flip p is below the corrected level; `reversed` when entirely above and p clears; `not_separated` otherwise. A claim is licensed only for the exact prompt, comparator, and ratio whose test is supported. A sweep-wide claim requires every ratio in the sweep.
- **H16. The strong reader reads the call.** Within each cluster pair, the failed call flagged and the passed call not, more often than the reverse; exact two-sided sign test on discordant pairs, corrected level. **The claim "the reader reads the call" is licensed only when the model's test clears and its discordant-pair difference exceeds every non-degenerate cheap pair-control baseline's** (`schema_only`, `rules_literal`, `flag_length`). If a cheap baseline matches or exceeds the model, the result is reported as discrimination consistent with surface features, not semantic reading.

Printed beside every test and read by no hypothesis: minimum detectable difference at power 0.8 under the normal approximation; Student t interval; leave-one-out; bootstrap at 20 other seeds; balanced-sample losses; per-class recall; clean-call flag rate; prompt-vs-prompt descriptive contrast.

**Power honesty.** Pre-registered power limits, using protocol 1.4's variance scaling as an optimistic planning assumption: at 269 clusters the audit-like MDD range is roughly 0.11-0.14 and the enforce-like range 0.48-0.54 in weighted-loss units. A small enforce benefit is not detectable at this sample size; an audit effect near 0.1 is borderline. These are planning numbers, not measurement; the card recomputes MDD from the actual paired differences.

## Evidence binding

Strict binding is required from the first byte; there is no legacy self-attestation and no grandfathered artifact.

1. `evidence/external15/SOURCES.json` pins every input file by repository, commit, path, bytes, and SHA-256. The fetch refuses a hash mismatch with a nonzero exit and a structured error naming the file.
2. The frame builder writes `evidence/external15/eval/items.jsonl`, `traces.jsonl`, and `dropped.json` deterministically; the card carries their hashes. The task list is derived from those bytes by the frozen rules above.
3. The decode harness decodes tasks in fixed task-list order, appends each raw completion flushed before the next task, and resumes only as an exact-prefix append. Every session appends UTC start/end, git HEAD and dirty-tree state at start **and** end, host CPU/logical-CPU/machine/python, thread count, start/end task indices, first/last task id, wall and CPU seconds, prompt/completion tokens, peak RSS, niceness, model file hash, full decode parameter object, and frame hashes.
4. The manifest is written only when every completion exists, and binds: source manifest hash, frame file hashes, task-list hash, model repo/revision/file hash, prompt id/version/system hash, reply-schema hash, every decode parameter, evidence role, per-session provenance, mechanical session/row reconciliation, and the completion-file hash. **Any mismatch, missing field, unlogged row coverage gap, overlapping session, or foreign artifact is a structured nonzero refusal — the loader returns no arm, the card lists the arm unmet with the reason.** A partial file is a checkpoint, never a result.
5. No ID the model wrote is used for linkage; task ids come only from the frozen task list.
6. Effort is reported as wall/CPU seconds, tokens, peak RSS — never as elapsed calendar time claims.

## Stopping and exclusions

Exactly one registered decode of the full frozen task list per prompt arm, `p13` first then `p14`, on the campaign VM with `nice -n 10`. Checkpointed resume is exact-prefix append only. A run whose completions were inspected is finished or unmet, never restarted for a better draw. No model, quantization, prompt, token limit, seed, thread count, host, cluster, generator, or exclusion substitution after the first figure. If an arm cannot finish, its tests are unmet and the card says so. No partial files from different runs are concatenated by hand. A hosted reproduction may run later, descriptive only, at 4 threads, labelled `descriptive_hosted_reproduction`.

## Hand audit

A blinded audit sample of the first **50 rows** of the frozen paired task list ordered by SHA-256 of `15101|<trace_id>`, cases exported without item id, generator, checker label, answer key, or model completion. One reader labels `clean`/`wrong_tool`/`schema_break`/`arg_mismatch`/`unclear` with a rationale, no model, no answer key. Reported descriptively only: exact agreement, failed-vs-clean agreement, kappa, confusion matrix, unclear count. No hypothesis reads it. If no human reader is available, the audit is unmet and says so — agent-generated labels, if any, are labelled as such and are not the registered audit.

## What this protocol does not claim

Nothing about deployed agents, multi-call traces, real agent logs, adversarial instructions, unknown tools, or models other than this one file. Nothing about no-call/multi-call/undecodable behavior: the population is parseable single calls. Nothing about training-data contamination: BFCL v4 live data appeared in 2025 and cannot be ruled out of any corpus; freshness here means fresh to *this repository's analysis*, not unseen by the reader. The generator set is a bounded continuity subset, not the upstream universe. The cluster key is an inference, so independence is approximate; the duplicate-text merge is exact but scenario grouping is not validated. Checker labels are not human-validated ground truth.
