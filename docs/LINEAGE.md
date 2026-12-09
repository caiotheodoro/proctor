# Lineage

Proctor takes three instruments that already exist and points them at one question they do not ask.

**The floor.** Assay prices a detector against `flag_everything` under more than one cost profile, and publishes the interval. The floor here is the same idea: an arm that flags every priced class, so a schema check cannot win by being quiet. The profiles are `audit` and `enforce` because a missed wrong transfer and a blocked legitimate transfer are different losses.

**The oracle.** The forge line (reconciliation, binder-versus-policy, and the scaffolds around them) generates a known violation set and recomputes it with a program. The retraction that started that line is the reason H4 exists: four training seeds whose spread exceeded the headline margin. Proctor publishes the spread beside the margin, and refuses the margin until four seeds exist. Seed 999 is held out of training and out of selection.

**The other question.** A transport benchmark that holds the task fixed and varies how the model reaches the tool answers which pipe a small model survives on. Proctor holds the pipe fixed, because there is no pipe: the trace is already a list of calls. The question is whether the call was the right one. A schema check answers a slice of that (`schema_break`) and is silent on `wrong_unit`, which is schema-legal.

The author works on an AI gateway. `docs/ETHICS.md` is the containment. This repo does not call that gateway, and no hypothesis depends on it.

## What predates proctor, and what it adds

| Predates proctor (outside work) | Proctor adds | Artifact |
|---|---|---|
| Input-schema validation that servers must perform (MCP spec) | The schema check as one priced arm among floors | `MEASUREMENT_CARD.json` `results.published.schema_enforce` |
| Answer-key call checkers (BFCL AST) | A program oracle that also prices result and description violations | `oracle/proctor_oracle/evaluate.py`; planned `PROTOCOL20_CARD.json` `own_terms.bfcl` |
| Prompt-injection classifiers (ProtectAI; the AgentDojo defense) | A description-poisoning class priced at HIGH | planned `PROTOCOL20_CARD.json` `arms.ext_protectai_desc` |
| Success and harm benchmarks (τ-bench, AgentDojo, AgentHarm) | Per-call, severity-weighted expected loss under `audit`, `enforce` and money | `CONTRACTS.md:139-144`; evidence/costs.json |
| Model risk judges (R-Judge, ToolEmu's evaluator) | The best-no-model-arm rule, with the floor registered before the run | planned `PROTOCOL20_CARD.json` `hypotheses.h20_audit` |

This section is positioning, not executed external evidence. The planned artifacts are named as planned because no pinned external asset was downloaded or run in wave 1.
