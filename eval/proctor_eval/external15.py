"""Protocol 1.5: the strong reader on fresh third-party live calls.

`docs/PRE-REGISTRATION-1.5.md`. Strict artifact integrity, provenance, exact scoring,
admission, audit and ordering helpers live in focused modules. This module keeps the public
protocol surface, hypothesis assembly and compare-only card entry point. No model is called.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

from proctor_schema import Violation

from proctor_eval import audit14
from proctor_eval import external13 as x
from proctor_eval.external13 import (
    ALPHA,
    RESAMPLES,
    Row,
    arm_block,
    frame_block,
    label_counts,
    load_frame,
    predictions,
    task_list_sha256,
)
from proctor_eval.external15_admission import (
    checkpoint_block,
    model_block,
    round26_effort_scope,
)
from proctor_eval.external15_core import (
    _rank,
    aligned_subset,
    clusters_of,
    decode_task_id_sha256,
    decode_task_rows,
    decode_tasks_bytes,
    exact_sign_p_unrounded,
    flag_length_pair_control,
    h16_primary_rows,
    label_weight,
    load_decode_tasks,
    matched_sample,
    pair_control,
    pair_controls,
    prevalence,
    ratio_key,
    ratio_loss,
    sample,
    sample_composition,
    task_ids_sha256,
    weighted_losses,
    write_decode_tasks,
)
from proctor_eval.external15_core import (
    comparison_test as _comparison_test_impl,
)
from proctor_eval.external15_integrity import (
    bound_arm_artifact,
    foreign_artifact_entry_reasons,
    load_arm_with_reasons,
    load_round26_descriptive_arm,
    strict_json_lines,
    strict_json_loads,
    strict_json_value_equal,
)
from proctor_eval.external15_integrity import (
    frame_hashes as integrity_frame_hashes,
)
from proctor_eval.external15_integrity import (
    load_arm as integrity_load_arm,
)
from proctor_eval.external15_integrity import (
    source_manifest_sha256 as integrity_source_manifest_sha256,
)
from proctor_eval.external15_spec import (
    AUDIT_ROWS,
    AUDIT_SEED,
    BOOTSTRAP_SEED,
    COMPARATORS,
    COMPLETION_ROW_KEYS,
    DECODE_TASKS_SHA256,
    DECODING_METADATA_KEYS,
    EFFORT_REQUIRED_KEYS,
    H16_PRIMARY_SUBSET_SHA256,
    HOST_REQUIRED_KEYS,
    HOSTED_EVIDENCE_ROLE,
    HOSTED_REPRODUCTION_THREADS,
    LEGACY_ROUND26_EFFORT_KEYS,
    LEGACY_ROUND26_SESSION_KEYS,
    LEVEL,
    MODEL_ARMS,
    MODEL_FILE,
    MODEL_LOAD_SESSION_KEYS,
    PAIR_BASELINES,
    PREFIX_CACHE_METADATA,
    PROMPTS,
    PROTOCOL,
    RATIO_KEYS,
    RATIO_LABELS,
    RATIOS,
    REGISTERED_DECODING,
    REGISTERED_EVIDENCE_ROLE,
    REGISTERED_FRAME_HASHES,
    REGISTERED_RUNTIME,
    REGISTERED_SOURCE_MANIFEST_SHA256,
    ROUND26_DEMOTED_ARTIFACT_SHA256,
    ROUND26_DEMOTION,
    ROUND26_EVIDENCE_STATUS,
    SESSION_REQUIRED_KEYS,
    SIGN_FLIP_SEED,
    SIGN_FLIPS,
    TESTS,
    UTC_Z_SECONDS_SHAPE,
)
from proctor_eval.external15_support import (
    arm_order_reasons,
    audit_cases_bytes,
    audit_rows,
    h16_claim,
    read_audit,
    session_time_endpoints,
    write_cases,
)
from proctor_eval.external15_unit_audit import (
    audit_path as unit_audit_path,
)
from proctor_eval.external15_unit_audit import (
    build as unit_audit_build,
)
from proctor_eval.protocol_common import (
    card_bytes,
    compare_only,
    schema_sha,
    system_sha,
    weighted_mean,
    write_bytes,
)
from proctor_eval.provenance import (
    _session_provenance_bound_p15 as _session_provenance_bound,
)
from proctor_eval.provenance import (
    reconcile_sessions,
    reconciliation_is_explicit,
)
from proctor_eval.provenance import (
    utc_z_seconds as _utc_z_seconds,
)
from proctor_eval.score import ROOT
from proctor_eval.stress12 import POWER

EVIDENCE = ROOT / "evidence" / "external15"
CARD = ROOT / "EXTERNAL15_CARD.json"

__all__ = [
    "ALPHA",
    "AUDIT_ROWS",
    "AUDIT_SEED",
    "BOOTSTRAP_SEED",
    "CARD",
    "COMPARATORS",
    "COMPLETION_ROW_KEYS",
    "DECODE_TASKS_SHA256",
    "DECODING_METADATA_KEYS",
    "EFFORT_REQUIRED_KEYS",
    "EVIDENCE",
    "Fraction",
    "H16_PRIMARY_SUBSET_SHA256",
    "HOST_REQUIRED_KEYS",
    "HOSTED_EVIDENCE_ROLE",
    "HOSTED_REPRODUCTION_THREADS",
    "LEGACY_ROUND26_EFFORT_KEYS",
    "LEGACY_ROUND26_SESSION_KEYS",
    "LEVEL",
    "MODEL_ARMS",
    "MODEL_FILE",
    "MODEL_LOAD_SESSION_KEYS",
    "PAIR_BASELINES",
    "POWER",
    "PREFIX_CACHE_METADATA",
    "PROMPTS",
    "PROTOCOL",
    "RATIO_KEYS",
    "RATIO_LABELS",
    "RATIOS",
    "REGISTERED_DECODING",
    "REGISTERED_EVIDENCE_ROLE",
    "REGISTERED_FRAME_HASHES",
    "REGISTERED_RUNTIME",
    "REGISTERED_SOURCE_MANIFEST_SHA256",
    "RESAMPLES",
    "ROUND26_DEMOTED_ARTIFACT_SHA256",
    "ROUND26_DEMOTION",
    "ROUND26_EVIDENCE_STATUS",
    "Row",
    "SESSION_REQUIRED_KEYS",
    "SIGN_FLIP_SEED",
    "SIGN_FLIPS",
    "TESTS",
    "UTC_Z_SECONDS_SHAPE",
    "Violation",
    "aligned_subset",
    "arm_block",
    "arm_order_reasons",
    "audit14",
    "audit_cases_bytes",
    "audit_rows",
    "bound_arm_artifact",
    "build",
    "card_bytes",
    "checkpoint_block",
    "clusters_of",
    "comparison_test",
    "decode_task_id_sha256",
    "decode_task_rows",
    "decode_tasks_bytes",
    "exact_sign_p_unrounded",
    "flag_length_pair_control",
    "foreign_artifact_entry_reasons",
    "frame_block",
    "frame_hashes",
    "h16_claim",
    "h16_primary_rows",
    "label_counts",
    "label_weight",
    "load_arm",
    "load_arm_with_reasons",
    "load_decode_tasks",
    "load_frame",
    "load_round26_descriptive_arm",
    "main",
    "matched_sample",
    "model_block",
    "pair_control",
    "pair_controls",
    "predictions",
    "prevalence",
    "published",
    "ratio_key",
    "ratio_loss",
    "read_audit",
    "reconcile_sessions",
    "reconciliation_is_explicit",
    "round26_effort_scope",
    "sample",
    "sample_composition",
    "schema_sha",
    "session_time_endpoints",
    "source_manifest_sha256",
    "strict_json_lines",
    "strict_json_loads",
    "strict_json_value_equal",
    "system_sha",
    "task_ids_sha256",
    "task_list_sha256",
    "weighted_losses",
    "weighted_mean",
    "write",
    "write_cases",
    "write_decode_tasks",
    "x",
    "_rank",
    "_session_provenance_bound",
    "_utc_z_seconds",
]


def frame_hashes(evidence: Path = EVIDENCE) -> dict[str, str]:
    return integrity_frame_hashes(evidence)


def source_manifest_sha256(evidence: Path = EVIDENCE) -> str:
    return integrity_source_manifest_sha256(evidence)


def load_arm(
    folder: Path, name: str, rows: list[Row], evidence: Path = EVIDENCE
) -> tuple[tuple[dict, list[str]] | None, list[str]]:
    """Registered admission entry point kept monkeypatch-compatible at this public surface."""
    return integrity_load_arm(
        folder,
        name,
        rows,
        evidence,
        frame_hash_reader=frame_hashes,
        source_manifest_reader=source_manifest_sha256,
    )


def comparison_test(
    model: list[float], comparator: list[float], clusters: list[str], comparator_name: str
) -> dict[str, Any]:
    return _comparison_test_impl(model, comparator, clusters, comparator_name, resamples=RESAMPLES)


def build(evidence: Path = EVIDENCE) -> dict[str, Any]:
    unmet: list[str] = []
    frame_path = evidence / "eval" / "items.jsonl"
    card: dict[str, Any] = {
        "alpha": ALPHA,
        "bootstrap_resamples": RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "interval_level": round(LEVEL, 6),
        "minimum_detectable_difference_method": (
            "normal approximation at power 0.8 over cluster-level paired differences"
        ),
        "models": {},
        "post_hoc_to": ["1.0.0", "1.1.0", "1.2.0", "1.3.0", "1.4.0"],
        "power_for_detectable_difference": POWER,
        "protocol": PROTOCOL,
        "ratios": {
            ratio_key(ratio): {
                "continuity_label": RATIO_LABELS.get(ratio_key(ratio)),
                "fn_over_fp": float(ratio),
            }
            for ratio in RATIOS
        },
        "sign_flip_flips": SIGN_FLIPS,
        "sign_flip_seed": SIGN_FLIP_SEED,
        "tests": {},
        "tests_in_family": TESTS,
        "unit": (
            "inferred live-id scenario group merged across exact duplicate question texts; "
            "intervals resample whole matched cluster pairs"
        ),
        "unmet": unmet,
    }
    unmet.append(
        "registered H15/H16 protocol-1.5 model-arm evidence: unavailable because the "
        "round-26 decode used generation n_threads=3 with omitted n_threads_batch, "
        "which fell through to 8 batch/prompt-processing threads on the recorded host; "
        "the one allowed decode is consumed and its outputs are demoted to post-hoc "
        "descriptive non-registered evidence"
    )
    if not frame_path.is_file():
        unmet.extend(
            [
                (
                    "fresh v4 frame: evidence/external15/eval/items.jsonl is absent; "
                    "fetch, build and freeze the frame before decode"
                ),
                "model arm ext15_qwen14b_q4_p13: no frozen task list exists before the frame",
                "model arm ext15_qwen14b_q4_p14: no frozen task list exists before the frame",
                "registered human audit: no frozen task list exists before the frame",
            ]
        )
        card["published"] = published(card)
        return card

    rows_all = load_frame("eval", evidence)
    rows = sample(evidence)
    frame = prevalence(rows_all)
    arm_fns = {
        "flag_everything": x.flag_everything,
        "flag_nothing": x.flag_nothing,
        "rules_literal": x.rules_literal,
        "schema_only": x.schema_only,
    }
    arm_preds: dict[str, list[list[Violation]]] | None = None
    comparator_preds: dict[str, list[list[Violation]]] | None = None
    comparator_blocks: dict[str, Any] | None = None
    controls: dict[str, Any] | None = None
    tests: dict[str, Any] = {}
    models: dict[str, Any] = {}
    checkpoints: dict[str, Any] = {}

    def compute_cheap_arms() -> None:
        """Cheap outcomes are computed only once an admissible model artifact exists."""
        nonlocal arm_preds, comparator_preds, comparator_blocks, controls
        if arm_preds is not None:
            return
        arm_preds = {name: predictions(rows, arm) for name, arm in arm_fns.items()}
        comparator_preds = {name: arm_preds[name] for name in COMPARATORS}
        comparator_blocks = {}
        for name, preds in comparator_preds.items():
            comparator_blocks[name] = {
                "balanced_sample": arm_block(rows, preds),
                "prevalence_weighted": {
                    ratio_key(ratio): weighted_mean(weighted_losses(rows, preds, ratio, frame))
                    for ratio in RATIOS
                },
            }
        h16_rows = h16_primary_rows(rows)
        h16_preds = {
            name: aligned_subset(rows, preds, h16_rows) for name, preds in arm_preds.items()
        }
        controls = pair_controls(h16_rows, h16_preds)

    loaded_arms: dict[str, tuple[dict, list[str]]] = {}
    for name in MODEL_ARMS:
        loaded, reasons = load_round26_descriptive_arm(evidence / "eval" / name, name, rows)
        if loaded is None:
            detail = "; ".join(reasons) if reasons else "no finished, pinned completions file"
            unmet.append(f"model arm {name}: {detail}")
            partial = checkpoint_block(evidence / "eval" / name, rows, name)
            if partial is not None:
                checkpoints[name] = partial
            continue
        loaded_arms[name] = loaded

    order_block: dict[str, Any] = {
        "rule": "p14 is ordered only after the strictly bound p13 artifact is complete",
        "status": "not decidable before both model artifacts exist",
        "timestamp_evidence": "self-written decode timestamps; not independent wall-clock proof",
    }
    p13_name = "ext15_qwen14b_q4_p13"
    p14_name = "ext15_qwen14b_q4_p14"
    if p14_name in loaded_arms:
        if p13_name not in loaded_arms:
            order_reasons = ["the strict p13 artifact is not admitted"]
        else:
            order_reasons = arm_order_reasons(loaded_arms[p13_name][0], loaded_arms[p14_name][0])
        if order_reasons:
            unmet.append(
                "model arm ext15_qwen14b_q4_p14: prompt-order binding failed: "
                + "; ".join(order_reasons)
            )
            del loaded_arms[p14_name]
            order_block["status"] = "failed: " + "; ".join(order_reasons)
        else:
            order_block["status"] = (
                "artifact timestamps satisfy the recorded p13-before-p14 order "
                "for the demoted outputs"
            )
    for name, loaded in loaded_arms.items():
        compute_cheap_arms()
        assert comparator_preds is not None
        models[name], model_tests, _preds = model_block(
            name, loaded[0], loaded[1], rows, comparator_preds, frame
        )
        tests.update(model_tests)
    for name in MODEL_ARMS:
        key = f"h16_{name}"
        if key in tests and controls is not None:
            tests[key]["cheap_control_comparison"] = h16_claim(tests[key], controls)
    audit, audit_unmet = read_audit(evidence, rows)
    if audit_unmet:
        unmet.append(audit_unmet)
    h16_rows = h16_primary_rows(rows)
    if task_list_sha256(h16_rows) != H16_PRIMARY_SUBSET_SHA256:
        unmet.append("H16 primary same-item subset does not match its pre-outcome frozen hash")
    decode_tasks_path = evidence / "eval" / "decode_tasks.jsonl"
    decode_tasks_raw = decode_tasks_path.read_bytes() if decode_tasks_path.is_file() else None
    decode_inputs = {
        "fields": ["call", "question", "task_id", "tools"],
        "task_id_content_limitation": (
            "task_id is not prompt content and there are no separate label/generator/item "
            "fields, but every current task_id embeds the source item id and generator "
            "in its identifier string; decode-input blindness is therefore imperfect"
        ),
        "path": "evidence/external15/eval/decode_tasks.jsonl",
        "regenerates_from_scoring_frame": decode_tasks_raw == decode_tasks_bytes(rows),
        "sha256": hashlib.sha256(decode_tasks_raw).hexdigest() if decode_tasks_raw else None,
        "task_id_list_sha256": (
            decode_task_id_sha256(
                strict_json_lines(decode_tasks_raw.decode(), "decode_tasks.jsonl")
            )
            if decode_tasks_raw
            else None
        ),
    }
    if (
        decode_inputs["sha256"] != DECODE_TASKS_SHA256
        or not decode_inputs["regenerates_from_scoring_frame"]
    ):
        unmet.append(
            "labelless decode task list: absent, substituted, or not reproducible "
            "from the frozen frame"
        )
    unit_audit = unit_audit_build(evidence)
    card.update(
        {
            "arm_order_binding": order_block,
            "audit": audit,
            "checkpoints": checkpoints,
            "cheap_pair_controls": controls,
            "comparators": comparator_blocks,
            "frame": {
                "eval": {
                    **frame_block("eval", rows_all, evidence),
                    "dropped_sha256": frame_hashes(evidence)["dropped"],
                },
                "prevalence": frame,
            },
            "crash_recovery": {
                "rule": "fail_closed_unlogged_rows",
                "status": (
                    "completion rows outside closed session records are never deleted, "
                    "rewritten, estimated or resumed over; they make the checkpoint "
                    "permanently unadmissible. Gracefully closed exact-prefix sessions can resume."
                ),
                "unrecoverable_modes": [
                    "SIGKILL or power loss after row flush but before session close",
                    "partial or corrupt completion/session bytes after power loss",
                ],
            },
            "cost_continuity": {
                "enforce_scale": (
                    "ratio 0.2 loss is fp + 0.2*fn; legacy enforce is 5*fp + fn, "
                    "exactly five times that loss. Continuity is proportional up to the "
                    "positive scale factor 5, not equality in numeric units."
                ),
                "planning_units": (
                    "enforce-like planning numbers inherited in legacy enforce units must "
                    "be divided by 5 before comparison with ratio-0.2 losses; power in "
                    "effect-size units is unchanged because effects scale too."
                ),
                "prevalence_weighting_transport": (
                    "the marginal prevalence weights define the weighted matched-pair "
                    "estimand only; they are not a transport correction to all admitted "
                    "v4 rows and do not correct generator/category/failure-class mix or "
                    "conditioning on clusters with both pass and fail."
                ),
            },
            "decode_inputs": decode_inputs,
            "evidence_status": ROUND26_DEMOTION,
            "execution_binding": {
                "clean_tree_design": (
                    "decode output is written outside the repository and copied into "
                    "evidence only after inference, so session start/end clean-tree flags "
                    "are not made false by the artifact bytes themselves"
                ),
                "loader_requirements": [
                    "llama-cpp-python 0.3.38",
                    "n_gpu_layers 0 CPU-only construction",
                    "generation n_threads and n_threads_batch both exactly 3",
                    "exact completion-row, session-object, host-object and effort-object keys",
                    "effort gpu null and usd 0 for CPU evidence",
                    "exact niceness 10",
                    "one consistent host identity across sessions",
                    "one constant git HEAD across session endpoints",
                    "clean start and end git tree flags",
                ],
                "residual_self_attestation": (
                    "host, git, timestamp and resource fields are written by the decode "
                    "harness; admission binds their consistency but cannot prove an "
                    "operator did not forge them"
                ),
            },
            "label_source": "the BFCL leaderboard checker; not human-validated ground truth",
            "pre_result_deviations": [
                (
                    "limited pre-freeze shape/parser inspection of individual upstream rows "
                    "is recorded in docs/DECISIONS.md on 2026-12-06; protocol 1.5 is not "
                    "a perfectly blind prospective replication"
                ),
                (
                    "post-freeze non-inspection is procedural self-attestation; artifacts "
                    "cannot independently prove what the operator viewed"
                ),
            ],
            "sample": {
                "composition": sample_composition(rows),
                "h16_primary": {
                    "clusters": len({trace["cluster_id"] for _, trace in h16_rows}),
                    "generator_covariance": (
                        "all primary pairs remain different-generator pairs; any licensed "
                        "result is narrow operational checker-status discrimination, not "
                        "unqualified semantic-reading evidence"
                    ),
                    "rule": "same item_id and same question text inside each frozen pair",
                    "subset_sha256": task_list_sha256(h16_rows),
                    "tasks": len(h16_rows),
                },
                "labels": label_counts(rows),
                "selection": "all eligible clusters; generator-counterbalanced greedy pairs",
                "task_list_sha256": task_list_sha256(rows),
                "tasks": len(rows),
            },
            "sources": json.loads((evidence / "SOURCES.json").read_text())["sources"],
            "unit_integrity": {
                "affected_item_ids": unit_audit["affected_item_ids"],
                "corrected_cluster_count": unit_audit["corrected"]["cluster_count"],
                "frozen_cluster_count": unit_audit["frozen"]["cluster_count"],
                "frozen_frame_status": "off-unit for the intended registered unit",
                "outcome_rescore": unit_audit["outcome_rescore"],
                "reassigned_trace_row_count": unit_audit["reassigned_trace_row_count"],
                "source": "evidence/external15/unit_audit.json",
                "status": (
                    "frozen implementation artifacts are off-unit; no inference is rerun "
                    "and no corrected outcome is estimated"
                ),
            },
            "models": models,
            "tests": tests,
        }
    )
    card["published"] = published(card)
    return card


def published(card: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "interval_level_percent": round(100 * card["interval_level"], 2),
        "model_evidence_status": ROUND26_EVIDENCE_STATUS,
        "registered_protocol_1_5_model_evidence": False,
        "tests": card["tests_in_family"],
    }
    sample = card.get("sample")
    if sample:
        out["sample_tasks"] = sample["tasks"]
        out["sample_clusters"] = sample["composition"]["clusters"]
    frame = card.get("frame", {}).get("prevalence")
    if frame:
        out["frame_failed_rate"] = round(frame["failed_rate"], 4)
        out["frame_failed_rows"] = frame["failed_rows"]
        out["frame_rows"] = frame["rows"]
    unit_integrity = card.get("unit_integrity")
    if unit_integrity:
        out["unit_integrity"] = {
            "corrected_cluster_count": unit_integrity["corrected_cluster_count"],
            "frozen_cluster_count": unit_integrity["frozen_cluster_count"],
            "frozen_frame_off_unit": True,
            "reassigned_trace_row_count": unit_integrity["reassigned_trace_row_count"],
        }
    return out


def write(card: dict[str, Any], path: Path = CARD) -> None:
    write_bytes(path, card_bytes(card))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.external15")
    parser.add_argument("command", choices=("card", "check", "write-cases", "write-decode-tasks"))
    args = parser.parse_args(argv)
    if args.command == "write-decode-tasks":
        path = EVIDENCE / "eval" / "decode_tasks.jsonl"
        print(path, write_decode_tasks(path, sample()))
        return
    if args.command == "write-cases":
        rows = sample()
        print(write_cases(EVIDENCE, rows))
        return
    card = build()
    if args.command == "card":
        write(card)
        print(CARD)
        return
    failures = []
    card_failure = compare_only(CARD, card_bytes(card))
    if card_failure is not None:
        failures.append(card_failure)
    rows = sample()
    cases_path = EVIDENCE / audit14.AUDIT_DIR / "cases.jsonl"
    cases_failure = compare_only(cases_path, audit_cases_bytes(rows))
    if cases_failure is not None:
        failures.append(cases_failure)
    unit_failure = compare_only(unit_audit_path(), card_bytes(unit_audit_build()))
    if unit_failure is not None:
        failures.append(unit_failure)
    if failures:
        for failure in failures:
            print(failure, file=sys.stderr)
        raise SystemExit(1)
    print("EXTERNAL15_CARD.json regenerates byte for byte")
    print("evidence/external15/audit/cases.jsonl regenerates byte for byte")
    print("evidence/external15/unit_audit.json regenerates byte for byte")


if __name__ == "__main__":
    main()
