# Method

The population is a program. A request is a record. A tool call is a record. The violation set is recomputed from those records by `evaluate`, which calls no model. That is the whole method. The arms are different predictors of a set the oracle already has.

## Draw

`forge` walks the cells in `CONTRACTS.md` section 6. For each cell it draws a request from `random.Random(data_seed)`, builds the fixture, renders the trace with the cell's one mutation, and asks the oracle for the violation set. The intended class set is empty for `clean` and the singleton of the cell name otherwise. Disagreement regenerates, up to 20 times, then aborts. The task stores the oracle's set, so a later `evaluate` on the same pair returns the same set. The self-check is that second call plus the class-set comparison.

Reseeding is byte-identical: the canonical JSON of a split does not change between processes.

## Score

Each arm maps `(task, trace)` to a list of violations. Loss uses the weights and the two profiles. The bootstrap is paired when two arms are compared, so a task that is hard for both does not inflate the difference.

`flag_everything` predicts every class the contract knows how to price. It is allowed to be right about a violation and still lose, because the false positives are priced. That is why it is the floor and not a straw man made of empty predictions.

Post hoc, 2026-12-01: that sentence does not survive measurement. The empty prediction is not a straw man here; it beats `flag_everything` on both profiles, because the false positives the paragraph above describes cost more than every miss put together. `flag_everything` misses nothing and pays for false alarms on every task. The arithmetic is `results.post_hoc.constant_arm_crossover` in the card and the entry of that date in `docs/DECISIONS.md`.

`schema_only` predicts only `schema_break`. On `wrong_unit` its recall is defined to be the quantity H3 checks, and the implementation is not given a special case that peeks at the unit.

## Judge and trained arm

Both see the user message described in the contract and do not see `violations`. Parsing is strict JSON. Failure is an empty set, which is a real prediction: on a dirty task it is all false negatives, on a clean task it is a perfect score. That asymmetry is why an empty parse is reported as a parse miss in the artifact (`parse_misses`) and still enters the loss as an empty set. The raw text of every completion is saved beside the artifact, and the card recomputes the loss and the count from it; a number with no such file behind it does not enter the card (`docs/DECISIONS.md`, 2026-12-02).

Training reward is the negative `audit` loss of the parsed completion against the oracle. The oracle is not inside the prompt. Four seeds are four processes. The exclusion assertion runs before any step: `fit` refuses a row that is not a train row before it imports a model library.

Post hoc harness correction, 2026-12-09: SFT, GRPO and decode now share the pinned Qwen2.5 chat serialization instead of the former raw concatenation. `fit` validates fixed probe renderings and token ids before importing training libraries or reaching an optimizer step; a tokenizer that renders the wrong roles, omits the generation prompt or assistant close, maps the role markers to wrong ids, tokenizes a correct rendering incorrectly, or adds tokens outside the template by default is refused. SFT serializes system, user and assistant gold JSON as one full chat-template rendering. GRPO and decode serialize the same system/user messages with `add_generation_prompt=True`. Training and decode tokenize those renderings with `add_special_tokens=False`, so no token outside the template is added. SFT encoding first measures the untruncated rows and refuses the run rather than silently truncating away the assistant target. That serialization correction did not itself mask labels, rerun a model, or change any published loss.

Post hoc harness correction, 2026-12-09 (label masking): SFT rows are tokenized unpadded, and the collator pads each batch dynamically. Supervised labels are `-100` at every padding position and at every token through the serialized generation prompt; only the continuation after that prompt — the assistant gold JSON and the chat template's assistant-turn close — trains. The encoder refuses a row whose full tokenization does not keep the exact prompt-token prefix or whose assistant target is empty, and label alignment refuses a nonbinary attention mask, a shape mismatch, or padded tokens that do not preserve the unpadded token order. This is a training-correctness correction only: no model was trained or decoded, no published loss changes, and no model-quality improvement is claimed.

## Post hoc block

`eval/proctor_eval/posthoc.py` scores three predictors that are not protocol arms: `flag_nothing`, the gold set as a ceiling, and a lookup table from trace shape to the most common training label. It also reports the distinct per-task losses in each cell, a bootstrap that resamples inside cells, and the model-free means on eight fresh data seeds. Means there are exact: every loss is an integer, so the card stores the total and the count. Nothing in that block is a hypothesis, and none of it changes `h1`–`h4`.

## Card

`proctor card` writes `MEASUREMENT_CARD.json`. It will not write a card that drops a model-arm block the committed card has; `docs/REPRODUCTION.md` has the table. Fields that do not exist yet are listed under `unmet` and the verdict is `NOT_VERIFIED`. The command exits 0 when the JSON is well formed, including that verdict. `make validate` does not need a GPU, a key, or a network.
