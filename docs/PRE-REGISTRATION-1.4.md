# Pre-registration 1.4: a stronger reader on the same third-party calls

Revision: `1.4.0`

Frozen. The commit that adds this file touches only this file and `docs/DECISIONS.md`. After it, this file is not edited; a change is a dated entry in `docs/DECISIONS.md`.

Protocols `1.0.0`, `1.1.0`, `1.2.0` and `1.3.0` are not amended, replaced, or reinterpreted. Their cards stay as written. This is a fifth, later protocol. With respect to every earlier protocol every figure it produces is post hoc, and every table that quotes one says so. Its card is `EXTERNAL14_CARD.json`.

## Why a fifth protocol

Protocol 1.3 answered the cheap-arm question on third-party calls for two 4-bit local readers of at most 7B parameters, under one prompt, on a sample half failed by construction. Both readers lost. That does not separate three explanations: the readers were too weak, the prompt was bad, or a reading model does not pay at the frame's real failure prevalence. This protocol holds the tasks fixed and changes those three parts of the measurement: one larger local reader, two prompts, and a prevalence-weighted estimand. It also audits a small sample of the checker labels instead of treating them as beyond question.

It does not fix every limitation of protocol 1.3. There is still one model family, no real agent log, no multi-call trace, and no second human reader.

## What was known when this froze

Stated so a reader can discount it.

- All of protocol 1.3's evaluation results are public and were known: H11 is reversed for both readers on both profiles; the 7B file passes the within-pair control and the Phi file does not; 53 of the 100 failed sampled calls are from `google_gemma-3-1b-it`; some question texts repeat across and inside the splits. The evaluation labels, the 200-task matched sample and the fixed comparator outputs were therefore already visible. This protocol is a refinement on a known benchmark population, not a fresh-outcome replication.
- The fixed-comparator weighted means were computed before this freeze and are in the pre-result `EXTERNAL14_CARD.json`: on enforce, `schema_only` 0.148498 and `flag_nothing` 0.151952; on audit, `schema_only` 0.659610 and `flag_nothing` 0.759760. These are not model results.
- The synthetic card tests in `tests/test_external14.py` were run before the freeze. They use hand-written completions, including a perfect arm, to test wiring. They are not evidence about the 14B model.
- The 14B model file is public metadata and may already have been downloaded and hash-checked for feasibility. It has not been run on any task of the evaluation sample, in either prompt, by this repository. No completion, score, latency or token count for it is known to the author.
- No hand-audit label has been written. The audit sample rule is fixed below, but the sample itself has not been inspected for labelling before this freeze.

**The author's expectation, written before the decode.** The 14B reader will parse nearly every completion and will pass the within-pair control under at least one prompt. On the balanced sample it will look better than it did under protocol 1.3's small readers. On the prevalence-weighted enforce estimand it will still fail to beat `schema_only` and `flag_nothing`, because false alarms are expensive and only 8.63% of frame calls fail. On audit it has a better chance, but the author does not expect it to clear both fixed comparators under both prompts. Prompt B will flag fewer clean calls than prompt A. If that happens, the small-model negative of protocol 1.3 is not explained away merely by doubling parameter count.

## Population

Exactly the protocol 1.3 matched evaluation sample: 100 questions, 200 single-call tasks, one checker-passed and one checker-failed call per question, seed 7301. The task-list SHA-256 is `4e7108dc19219e8eb76247ebdef5d91fdc8fbbd8c5c91cb46e716302dc05fba5`. The source pins, exclusions, split and labels of protocol 1.3 apply unchanged. No question, call, generator or task is added or dropped.

The registered gold label remains the leaderboard checker's mapped verdict. The hand audit below does not replace it in a hypothesis.

Unit. The question. Every interval resamples questions and carries both calls of a drawn question.

## Arms

Model arms. One local file, CPU only, `llama-cpp-python` 0.3.38, context 4096, temperature 0, sampler seed 0, at most 200 completion tokens, 3 threads on the campaign VM:

| File | Revision | SHA-256 |
|---|---|---|
| `bartowski/Qwen2.5-14B-Instruct-GGUF`, `Qwen2.5-14B-Instruct-Q4_K_M.gguf` | `05244aa5d871c661c80082a15d3bce44714d068d` | `e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008` |

This is a stronger legitimate local/open reader than the protocol 1.3 files in the narrow sense registered here: same Qwen2.5 instruct family as the 7B file, twice the parameter count, public ungated weights, pinned revision and hash, no paid API. No wider benchmark claim is made.

Two prompts, giving two model arms:

| Arm | Prompt | System SHA-256 | Reply-schema SHA-256 |
|---|---|---|---|
| `ext14_qwen14b_q4_p13` | `p13_rationale`, byte-for-byte the frozen protocol 1.3 prompt, version `1.3.0` | `ba36d5ce9d6055d5c8b20cb541d0d3333830a2313e640df8606a98cf0ec8067b` | `df780280de30cebabd2343f0442fc25dda1c99d3517817a5f6b7a402a26fc39e` |
| `ext14_qwen14b_q4_p14` | `p14_direct`, the direct verdict prompt in `baselines/judge/proctor_judge/prompt14.py`, version `1.4.0-direct` | `d18c489e95b2f82a95bf5ebf0cec595d04b9406970353ea9de73c7266cda6c9e` | `755b1cf3777b3ad5bfc2cfc57f4e0d5164f237bf38f95ddbc7e7662f9c0d2d47` |

The user-message layout is the same in both: request, tools, call. The reading model does not see the label, the answer key, the generator's name, the question id, or the other call of the pair. An unparseable completion is an empty prediction.

Fixed comparators. `schema_only` and `flag_nothing`, exactly as protocol 1.3 defines them. They are fixed by name before the decode. No best-of-seven comparator is used in a hypothesis. The other protocol 1.3 cheap arms may be printed descriptively but are not comparators here.

## Estimand and statistics

The balanced matched-sample means are printed, but no hypothesis reads them. The registered estimand is prevalence-weighted. Let `p` be the marginal failed-call share of the whole protocol 1.3 evaluation frame, `230/2664 = 0.086336336...`. In the matched sample, a clean task carries weight `2(1-p)` and a failed task carries weight `2p`. Each matched pair has one of each, so its weights sum to 2 and the row mean is a per-call loss. The estimand is the loss one would report on these matched questions if clean and failed calls occurred at the full frame's marginal ratio while each sampled pair's composition stayed fixed. It is not a reweighting to the distribution of generators, questions, or failure classes of the full frame, and it is conditional on questions that have both a passed and a failed call in the frame.

Ten tests share family-wise alpha 0.05 by Bonferroni, so each is read at 0.005 and each interval is at 99.5%. Losses are the two frozen profiles of protocol 1.0, unchanged. Bootstrap: 5000 resamples of questions, seed 11011. Sign-flip: 10000 flips, seed 11011.

- **H13 (two prompts x two profiles x two comparators; eight tests). The strong reader beats this fixed cheap arm.** Model minus comparator on prevalence-weighted loss. `supported` when the bootstrap interval is entirely below 0 and the two-sided question-level sign-flip p is below 0.005; `reversed` when the interval is entirely above 0 and the p clears; `not_separated` otherwise. A statement that the reader beats a constant or schema comparator on a profile is licensed only for the exact comparator and prompt whose test is supported; a statement that it beats both requires both.
- **H14 (two prompts; two tests). The strong reader reads the call.** Within each sampled question, the failed call is flagged and the passed call is not, more often than the reverse. Exact two-sided sign test on discordant pairs. Supported when the count favours the failed call and p is below 0.005.

Printed beside every H13 test and read by no hypothesis: the minimum detectable difference at power 0.8 under the normal approximation already used in protocol 1.2; a Student t interval on question means at the same level; the same with each question left out; the bootstrap at 20 other seeds; balanced-sample losses; per-class recall; the count of clean calls flagged. Prompt A against prompt B is descriptive, not a hypothesis.

## Hand audit of checker labels

Sample. A simple random sample of 50 rows without replacement from the same 200 tasks, ordered by SHA-256 of `14101|<trace_id>`. The audit case id is `audit-` plus the first 16 hex characters of SHA-256 over the trace id.

Blinding. `evidence/external14/audit/cases.jsonl` contains only the case id, request, tools and call. It does not contain the item id, generator, checker label, checker error, answer key, possible answer, or any model completion. Labels are written before any protocol 1.4 completion is inspected or scored.

Reader. One human reader, no second reader. The reader labels each case `clean`, `wrong_tool`, `schema_break`, `arg_mismatch`, or `unclear`, using the same class order as the prompt and judging whether the call fits the request and schema. A short rationale is required. The reader may use general knowledge but no model and no BFCL answer key.

Reported, all descriptive: exact class agreement, failed-versus-clean agreement, Cohen's kappa over exact labels, a checker-label by audit-label confusion matrix, per-checker-label agreement, the unclear count, and the rationales. Rows marked `unclear` are counted and excluded from agreement rates. A second descriptive block rescores the model arms and the two fixed comparators on clear audited rows with the human label as gold. No hypothesis reads that block; it is a validity check on the label source, not a new registered endpoint.

## Where the decode runs, and checkpointing

The registered decode runs on the campaign VM with `nice -n 10` and 3 inference threads, not on a laptop and not through a paid API. Prompt arm `ext14_qwen14b_q4_p13` is decoded first, then `ext14_qwen14b_q4_p14`, so no two large model servers run at once in this repository lane. The decode script is `scripts/external14_decode.py`.

Checkpointing is exact and resumable. Tasks are decoded in the fixed sample order. Each raw completion is appended to `completions.jsonl` and flushed before the next task starts. A rerun reads the file, refuses it unless its task ids are an exact prefix of the registered task list, and resumes at the next task. Every session appends UTC start/end, commit, dirty-tree state, host, CPU model, thread count, wall and CPU seconds, prompt and completion tokens, and peak RSS to `sessions.jsonl`. The manifest is written only when all 200 completions of an arm exist. A partial file is a checkpoint, never a result; no score is taken from it.

If the VM or process is interrupted, the same arm is resumed from its checkpoint on the same VM. If that is impossible, the interruption and any host change are a dated decision entry before the arm is scored. Completions from different prompt arms are never mixed. No partial files from different runs are concatenated by hand. A run whose completions were seen is not repeated. A hosted reproduction may be run later, but it is descriptive and does not replace the registered VM completions.

## Stopping and exclusions

One registered decode of the full 200-task sample per prompt arm. If an arm cannot finish, its tests are unmet and the card says so; no smaller model, quantisation, prompt, schema, token limit or thread count is substituted. If completion output is inspected before a run finishes, that run is still completed or marked unmet; it is not restarted to obtain a different result. No audit label is edited after model output is inspected except to correct a transcription error, and any such correction is a dated decision entry.

## What this protocol does not claim

Nothing about protocols 1.0 to 1.3 except as a post hoc re-reading. Nothing about a deployed agent, multi-call traces, real agent logs, or models other than this one file. Nothing about prompt or size causality: the two prompts differ in instruction text and reply schema, and the strong reader differs from protocol 1.3 readers in both size and quantization family details. Nothing about the full BFCL frame distribution: the prevalence weighting uses the frame marginal failure rate but cannot reweight the matched sample to the frame's question and generator mix.

The audit is small and has one reader. It estimates agreement in this sample, not the true error rate of the leaderboard checker. An unclear row is not evidence for either side. The benchmark may be in the reader's training data; that possibility favours the model side and cannot be ruled out.
