# Related work

This map uses the source table supplied in issue #20. The issue records that each source was opened on 2026-12-09. Wave 1 performed no fresh network verification, so this is a documented positioning map rather than a newly executed literature review.

| Work | What it decides | Decider | Cost to run | How proctor differs |
|---|---|---|---|---|
| “The Berkeley Function Calling Leaderboard (BFCL): From Tool Use to Agentic Evaluation of Large Language Models”, Patil et al., ICML 2025, https://icml.cc/virtual/2025/poster/46593 | Whether a call matches a possible-answer key: function, parameters, types, values. | Program (AST checker) | CPU only | It checks a call against an answer key. It never reads results or tool descriptions, and it does not price errors. |
| “τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains”, Yao et al., 2024, arXiv:2406.12045 | Whether final database state equals the goal; pass^k. | Program on state, with a model-simulated user | Model calls for the user | Task-level success, not per-call violation pricing. |
| “Identifying the Risks of LM Agents with an LM-Emulated Sandbox” (ToolEmu), Ruan et al., 2023, arXiv:2309.15817 | Risk of agent actions. | Model tools and model safety evaluator | Model calls | A model judges risk. Proctor recomputes violations with a program. |
| “AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents”, Debenedetti et al., 2024, arXiv:2406.13352 | Task utility and injection success. | Deterministic functions over environment state | Model calls for the agent | It scores attacks on tool outputs and evaluates a detector defense. Proctor prices six classes per call, including poisoned descriptions. |
| “Llama Guard”, Inan et al., 2023, arXiv:2312.06674 | Content-safety category of a prompt or response. | Model | GPU or model API | Content harm, not tool-call correctness. |
| “NeMo Guardrails”, Rebedea et al., 2023, arXiv:2310.10501 | Whatever rails the developer writes. | Program and model | Depends on rails | A framework for writing rails, with no default tool-call checker to run. |
| “R-Judge”, Yuan et al., 2024, arXiv:2401.10019 | Whether a model judge spots risk in agent records. | Model judged against human labels | Model calls | It evaluates judges. Proctor evaluates detectors against a program oracle and cost profiles. |
| “ToolSword”, Ye et al., 2024, arXiv:2402.10753 | Unsafe model behaviour at input, execution and output stages. | Model behaviour, evaluated | Model calls | It measures model failures, not a gateway's allow/block decision. |
| “AgentHarm”, Andriushchenko et al., 2024, arXiv:2410.09024 | Whether agents complete harmful multi-step tasks. | Grading functions, some with a model | Model calls | Harmful intent, not wrong calls on benign intent. |
| “GuardAgent”, Xiang et al., 2024, arXiv:2406.09187 | Whether an action violates a request-specific policy. | A model writes guard code, and executed code decides | Model calls | Closest in spirit because a program decides, but the program is model-written per request rather than a fixed oracle. |
| “ShieldAgent”, Chen et al., 2025, arXiv:2503.22738 | Policy compliance via probabilistic rule circuits. | Model plus formal rules | Model calls | Policy rules are extracted from documents. Proctor's rules are the contract. |
| “CRITICTOOL”, Huang et al., 2025, arXiv:2506.13977 | Whether a model notices and corrects its own tool-call errors. | Model, evaluated | Model calls | Self-critique, not an external detector at a gateway. |
| “ToolCritic”, Hamad et al., 2025, arXiv:2510.17052 | Eight tool-use error types in dialogue. | Trained model critic | Model inference | The closest trained detector. It has no cost weighting, no oracle recomputation, and no trivial-floor rule. |
| Invariant guardrails, https://github.com/invariantlabs-ai/invariant (Apache-2.0) | User-written rules over traces. | Program | CPU | Rules are written per deployment, so there is no default configuration to run as an arm. |
| Guardrails, https://github.com/guardrails-ai/guardrails (Apache-2.0) | Input/output guards built from hub validators; structured output. | Program and model validators | Depends on validators | Its README does not describe validating tool-call arguments. |
| Model Context Protocol specification 2025-06-18, Tools, https://modelcontextprotocol.io/specification/2025-06-18/server/tools | Tools carry an input schema; servers must validate tool inputs. | Program | CPU | This is proctor's `schema_only` arm. |
| `protectai/deberta-v3-base-prompt-injection-v2`, Protect AI, https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2 (Apache-2.0) | Whether a text is prompt injection. | Model classifier | CPU | Comparator B. Its card warns of false positives on system-prompt-like text, and tool descriptions are such text. |

## Delta

Proctor adds three things: an oracle that recomputes the whole violation set, including result and description classes (`oracle/proctor_oracle/evaluate.py`); expected loss under two cost profiles and a money profile (`CONTRACTS.md`, evidence/costs.json when the stakes branch lands); and the rule that every detector is read against the best no-model arm. The head-to-head artifacts that would demonstrate the delta (`PROTOCOL20_CARD.json` and `evidence/protocol20/external_checker/`) are planned but absent. No external checker prediction, install success, or outcome is claimed here.

**Open:** the pinned BFCL and ProtectAI arms. Trigger: authorized network access to install the pinned checker/model assets, a protocol-2.0 dev split before freeze, and the eval split after freeze.
