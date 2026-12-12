# Targets are the table of contents. validate needs no key and no GPU.
export PYTHONPATH := $(CURDIR)/cli:$(CURDIR)/schema:$(CURDIR)/forge:$(CURDIR)/oracle:$(CURDIR)/eval:$(CURDIR)/baselines/schema_check:$(CURDIR)/baselines/judge:$(CURDIR)/model
.PHONY: help install lint test validate privacy-gate check-no-tbd check-paths leak-probe decisions-index-check costs costs-check \
        baselines judge card posthoc mutants publish-dry publish-check stress stress-check \
        stress12 stress12-check stress12-decode stress12-sensitivity \
        stress12-sensitivity-check external13 external13-check external13-fetch \
        external13-frame external13-decode external14 external14-check external14-decode external14-cases \
        external15 external15-check external15-fetch external15-frame external15-legacy-unit-audit external15-decode external15-cases \
        external15-tasks external16-check external-robustness external-robustness-check protocol20-external protocol20-dev-card protocol20 protocol20-check protocol20-train \
        protocol20-population-audit protocol20-population-audit-check protocol20-population-audit-deep-check \
        protocol20-comparator-contract protocol20-comparator-contract-check reproducibility-check

help: ## List targets.
	@grep -E '^[a-z0-9-]+:.*?## .*$$' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

install: ## uv sync with the dev group.
	uv sync --group dev

lint: ## ruff, then mypy, over packages, tests, and scripts.
	@set -e; \
	targets="scripts"; \
	for d in cli examples schema forge oracle eval baselines model cloud tests; do \
	  if [ -d $$d ]; then targets="$$targets $$d"; fi; \
	done; \
	uv run ruff check $$targets; \
	uv run ruff format --check $$targets; \
	MYPYPATH="$(PYTHONPATH)" uv run mypy -p proctor_schema -p proctor_forge -p proctor_oracle \
	  -p proctor_eval -p proctor_schema_check -p proctor_judge -p proctor_model -p proctor_cli

test: ## pytest. Skips with a notice until tests exist.
	@if ls tests/test_*.py >/dev/null 2>&1; then uv run pytest -q; else echo "test: no tests yet"; fi

leak-probe: ## 1.0 on a split with itself, 0.0 on train intersect test. Skips until the CLI exists.
	@if [ -f forge/proctor_forge/generate.py ]; then uv run python -m proctor_forge.leak_probe; else echo "leak-probe: generator not built yet"; fi

privacy-gate: ## Fail if a key-shaped string is in a tracked or untracked non-ignored file. Outside git, scan the tree.
	python3 scripts/privacy_gate.py

check-no-tbd: ## Fail on placeholder markers in markdown.
	@if grep -rnE '\b(TBD|TODO)\b' docs *.md --include='*.md'; then \
	  echo "check-no-tbd: placeholder found" >&2; exit 1; fi
	@echo "check-no-tbd: clean"

check-paths: ## Backticked repo paths exist or are declared planned in docs/HANDOFF.md.
	python3 scripts/check_paths.py

decisions-index-check: ## Fail unless docs/DECISIONS-INDEX.md regenerates byte for byte.
	python3 scripts/decisions_index.py --check

reproducibility-check: ## Compare-only check of the h4/judge regeneration ledger and release mismatch disclosure.
	uv run python -m proctor_eval.reproducibility check

validate: ## Exit condition.
	$(MAKE) lint
	$(MAKE) test
	$(MAKE) leak-probe
	$(MAKE) privacy-gate
	$(MAKE) check-no-tbd
	$(MAKE) check-paths
	$(MAKE) decisions-index-check
	$(MAKE) reproducibility-check
	$(MAKE) costs-check
	$(MAKE) stress-check
	$(MAKE) stress12-check
	$(MAKE) stress12-sensitivity-check
	$(MAKE) external13-check
	$(MAKE) external14-check
	$(MAKE) external15-check
	$(MAKE) external16-check
	$(MAKE) external-robustness-check
	$(MAKE) protocol20-check
	$(MAKE) protocol20-population-audit-check
	$(MAKE) protocol20-comparator-contract-check

baselines: ## Score the model-free arms and compare them with the committed card. Never writes the card.
	uv run python -m proctor_eval.cli baselines

judge: ## Score the pinned judge. Needs PROCTOR_JUDGE_BASE_URL.
	uv run python -m proctor_judge.cli --split test

card: ## Sole writer of MEASUREMENT_CARD.json. Refuses model-free drift or a dropped model-arm block.
	uv run python -m proctor_eval.cli card

posthoc: ## Refresh results.post_hoc and verdict_meaning in the committed card. Touches no other key.
	uv run python -m proctor_eval.cli posthoc

costs: ## Write evidence/costs.json from evidence/cost_inputs.json and the frozen 1.0 splits.
	uv run python scripts/derive_costs.py

costs-check: ## Fail unless evidence/costs.json regenerates byte for byte.
	uv run python scripts/derive_costs.py --check

stress: ## Protocol 1.1. Rewrite STRESS_CARD.json from the tree and evidence/stress. Calls no model.
	uv run python -m proctor_eval.stress card

stress-check: ## Protocol 1.1. Fail unless STRESS_CARD.json regenerates byte for byte.
	uv run python -m proctor_eval.stress check

stress12: ## Protocol 1.2. Rewrite STRESS12_CARD.json from the tree and evidence/stress12. Calls no model.
	uv run python -m proctor_eval.stress12 card

stress12-check: ## Protocol 1.2. Fail unless STRESS12_CARD.json regenerates byte for byte.
	uv run python -m proctor_eval.stress12 check

# ARM is a key of MODEL_PINS in eval/proctor_eval/stress12.py; GGUF is the pinned file on disk.
# The runtime is pinned here and installed into uv's cache, not into the project environment.
stress12-decode: ## Protocol 1.2. Decode one model arm on a CPU. Resumable. Needs ARM, GGUF, REPO, REVISION.
	uv run --with llama-cpp-python==0.3.38 python scripts/stress12_decode.py \
		--gguf $(GGUF) --repo $(REPO) --revision $(REVISION) --arm $(ARM) \
		--seed 6143 --per-recipe 2 --out evidence/stress12

stress12-sensitivity: ## Post hoc. Rewrite STRESS12_SENSITIVITY.json: other readings of the four 1.2 H8 tests.
	uv run python -m proctor_eval.sensitivity12 write

stress12-sensitivity-check: ## Post hoc. Fail unless STRESS12_SENSITIVITY.json regenerates byte for byte.
	uv run python -m proctor_eval.sensitivity12 check

external13: ## Protocol 1.3. Rewrite EXTERNAL13_CARD.json from evidence/external13. Calls no model.
	uv run python -m proctor_eval.external13 card

external13-check: ## Protocol 1.3. Fail unless EXTERNAL13_CARD.json regenerates byte for byte.
	uv run python -m proctor_eval.external13 check

# SRC is a scratch folder outside the tree. The fetch is the one step that opens a socket.
external13-fetch: ## Protocol 1.3. Download the pinned third-party files to SRC and check every hash.
	uv run python scripts/external13_fetch.py --out $(SRC)

external13-frame: ## Protocol 1.3. Rebuild evidence/external13/{dev,eval} from SRC and fail on any difference.
	uv run python -m proctor_forge.external --source $(SRC) --check

# ARM is a key of MODEL_PINS in eval/proctor_eval/external13.py; GGUF is the pinned file on disk.
external13-decode: ## Protocol 1.3. Decode one model arm on a CPU. Resumable. Needs ARM and GGUF.
	uv run --with llama-cpp-python==0.3.38 python scripts/external13_decode.py \
		--gguf $(GGUF) --arm $(ARM) --split eval --out evidence/external13

external14: ## Protocol 1.4. Rewrite EXTERNAL14_CARD.json from evidence/external14. Calls no model.
	uv run python -m proctor_eval.external14 card

external14-check: ## Protocol 1.4. Fail unless EXTERNAL14_CARD.json regenerates byte for byte.
	uv run python -m proctor_eval.external14 check

external14-cases: ## Protocol 1.4. Write the blinded hand-audit cases.
	uv run python -m proctor_eval.external14 write-cases

# ARM is a key of MODEL_ARMS in eval/proctor_eval/external14.py; GGUF is the pinned file on disk.
external14-decode: ## Protocol 1.4. Decode one prompt arm on a CPU. Resumable. Needs ARM and GGUF.
	uv run --with llama-cpp-python==0.3.38 python scripts/external14_decode.py \
		--gguf $(GGUF) --arm $(ARM) --threads 3 --out evidence/external14

mutants: ## Apply one-line mutations in a scratch copy and list the ones the tests let through. Slow.
	uv run python scripts/mutation_check.py

publish-dry: ## Stage the Hub cards. Uploads nothing.
	uv run python scripts/publish_hf.py --dry-run --only dataset
	uv run python scripts/publish_hf.py --dry-run --only dataset-card
	uv run python scripts/publish_hf.py --dry-run --only model-card
	uv run python scripts/publish_collection.py

publish-check: ## Fetch the live Hub cards and fail if any differs from MEASUREMENT_CARD.json. Uploads nothing.
	uv run --with huggingface_hub==2.6.0 python scripts/publish_hf.py --check

external15: ## Protocol 1.5. Rewrite EXTERNAL15_CARD.json from evidence/external15. Calls no model.
	uv run python -m proctor_eval.external15 card

external15-check: ## Protocol 1.5. Fail unless EXTERNAL15_CARD.json, audit cases and unit_audit.json regenerate byte for byte.
	uv run python -m proctor_eval.external15 check

# SRC is a scratch folder outside the tree. The fetch is the one step that opens a socket.
external15-fetch: ## Protocol 1.5. Download the pinned fresh-population files to SRC and check every hash.
	uv run python scripts/external15_fetch.py --out $(SRC)

external15-frame: ## Protocol 1.5. Strictly rebuild evidence/external15/eval from SRC and fail on any difference; the frozen off-unit frame fails this strict check.
	uv run python -m proctor_forge.external15 --source $(SRC) --check

external15-legacy-unit-audit: ## Protocol 1.5. Verify the frozen off-unit frame is unchanged and differs only as unit_audit.json records.
	uv run python -m proctor_forge.external15 --source $(SRC) --legacy-unit-audit

external15-cases: ## Protocol 1.5. Write the blinded hand-audit cases after the frame is frozen.
	uv run python -m proctor_eval.external15 write-cases

external15-tasks: ## Protocol 1.5. Rewrite the labelless frozen decode task list from the scoring frame.
	uv run python -m proctor_eval.external15 write-decode-tasks

external16-check: ## Protocol 1.6. Read-only gate: frozen bytes, stage-0-only surface, aggregate-only artifact. Writes nothing.
	uv run python scripts/check_external16_readonly.py


external-robustness: ## Post hoc. Rewrite EXTERNAL_ROBUSTNESS.json from frozen external evidence. Calls no model.
	uv run python -m proctor_eval.external_robustness write

external-robustness-check: ## Post hoc. Fail unless EXTERNAL_ROBUSTNESS.json regenerates byte for byte.
	uv run python -m proctor_eval.external_robustness check

# ARM is a key of MODEL_ARMS in eval/proctor_eval/external15.py; GGUF is the pinned file on disk.
# OUT must be outside the repository so inference can start and end with a clean git tree.
external15-decode: ## Protocol 1.5. Decode one prompt arm on a CPU. Resumable. Needs ARM, GGUF and OUT.
	uv run --with llama-cpp-python==0.3.38 python scripts/nice10_run.py \
		scripts/external15_decode.py --gguf $(GGUF) --arm $(ARM) --threads 3 --out $(OUT)

# Opens sockets to fetch pinned code and weights. Writes evidence/protocol20/external_checker/<arm>/.
# SPLIT is dev before the 2.0 freeze, eval after it. Never part of validate.
protocol20-external: ## Protocol 2.0. Run the pinned BFCL checker and injection classifier on SPLIT.
	$(MAKE) protocol20-comparator-contract-check
	uv run --isolated --python 3.12 --with pydantic==2.13.5 --with numpy==1.26.4 \
	  --with "bfcl_eval @ git+https://github.com/ShishirPatil/gorilla@1bb65c95e6dd49286eb427b308e6c91001e98ae9#subdirectory=berkeley-function-call-leaderboard" \
	  python scripts/nice10_run.py scripts/run_external_checkers.py --arm ext_bfcl_ast --split $(SPLIT)
	uv run --isolated --python 3.12 --with pydantic==2.13.5 --with torch==2.15.0 --with transformers==5.25.0 \
	  python scripts/nice10_run.py scripts/run_external_checkers.py --arm ext_protectai_desc --split $(SPLIT) \
	  --revision 90c9989b1a342275dd0d1a95aad283c04e075671

protocol20-dev-card: ## Protocol 2.0, before the freeze. Rewrite PROTOCOL20_DEV_CARD.json. Calls no model.
	uv run python -m proctor_eval.protocol20 dev-card

protocol20: ## Protocol 2.0. Rewrite PROTOCOL20_CARD.json from evidence/protocol20. Calls no model.
	uv run python -m proctor_eval.protocol20 card

protocol20-check: ## Protocol 2.0. Compare-only check of committed 2.0 cards and the freeze boundary.
	uv run python -m proctor_eval.protocol20 check

protocol20-comparator-contract: ## Protocol 2.0 pre-freeze. Rewrite the external comparator contract. No tools or outcomes.
	uv run python -m proctor_eval.external_comparator_contract write

protocol20-comparator-contract-check: ## Protocol 2.0 pre-freeze. Compare-only external comparator contract gate.
	uv run python -m proctor_eval.external_comparator_contract check
	uv run python -m proctor_eval.external_comparator_contract validate

protocol20-population-audit: ## Protocol 2.0 pre-freeze. Rewrite the population/envelope audit. Calls no model and no eval rows.
	uv run python -m proctor_eval.protocol20_population write

protocol20-population-audit-check: ## Protocol 2.0 pre-freeze. Fast structural audit check; the dev-row scan is explicit.
	uv run python -m proctor_eval.protocol20_population check

protocol20-population-audit-deep-check: ## Protocol 2.0 pre-freeze. Regenerate the full audit including dev rows, compare-only.
	uv run python -m proctor_eval.protocol20_population deep-check

protocol20-train: ## Protocol 2.0. Train one seed on Modal L4 and decode SPLIT. Never on the laptop.
	modal run cloud/modal_train.py --mode train --seed $(SEED) --split $(SPLIT) --population 2.0
