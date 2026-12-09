"""Protocol 1.4: one stronger reader, two prompts, fixed cheap comparators.

`docs/PRE-REGISTRATION-1.4.md`. The frame, weighted scoring, evidence admission, hosted
accounting and blind export machinery live in focused modules; this module keeps the public
protocol surface, hypothesis assembly and card entry points. No model is called here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from proctor_schema import Violation

from proctor_eval import audit14
from proctor_eval import external13 as x
from proctor_eval.external13 import (
    ALPHA,
    EVAL_ITEMS,
    EVAL_SAMPLE_SEED,
    PROFILES,
    RESAMPLES,
    Row,
    arm_block,
    frame_block,
    label_counts,
    load_frame,
    predictions,
    task_list_sha256,
)
from proctor_eval.external14_admission import (
    audit_subset_block,
    checkpoint_block,
    load_arm,
    load_hosted_reproduction_arm,
    model_block,
)
from proctor_eval.external14_blind import (
    blind_mapping,
    blinded_rows,
    load_blind_mapping,
    pair_completeness,
    score_predictions,
    write_blind_mapping,
)
from proctor_eval.external14_core import (
    comparison_test as _comparison_test_impl,
)
from proctor_eval.external14_core import (
    label_weight,
    prevalence,
    sample,
    weighted_losses,
)
from proctor_eval.external14_hosted import (
    HUMAN_AUDIT_UNAVAILABLE,
    _read_human_audit,
    hosted_archive_accounting,
    hosted_reproduction,
    prompt_comparison,
    read_audit,
    read_human_audit,
)
from proctor_eval.external14_spec import (
    BLIND_VERSION,
    COMPARATORS,
    EXPECTED_TASK_LIST_SHA256,
    HOSTED_ARCHIVE_NAME,
    HOSTED_ARCHIVE_RUN_ID,
    HOSTED_ARCHIVE_TRIGGER_COMMIT,
    HOSTED_ARCHIVE_ZIPS,
    HOSTED_BINDING_CORRECTION_COMMIT,
    HOSTED_EVIDENCE_ROLE,
    HOSTED_REPRODUCTION_THREADS,
    LEGACY_SESSION_STARTS,
    LEVEL,
    MODEL_ARMS,
    MODEL_FILE,
    PROMPTS,
    PROTOCOL,
    REGISTERED_DECODING,
    REGISTERED_EVIDENCE_ROLE,
    TESTS,
)
from proctor_eval.protocol_common import (
    card_bytes,
    compare_only,
    schema_sha,
    system_sha,
    weighted_mean,
)
from proctor_eval.provenance import reconcile_sessions, reconciliation_is_explicit
from proctor_eval.score import ROOT
from proctor_eval.stress12 import POWER

EVIDENCE = ROOT / "evidence" / "external14"
EVIDENCE_13 = ROOT / "evidence" / "external13"
CARD = ROOT / "EXTERNAL14_CARD.json"

__all__ = [
    "ALPHA",
    "BLIND_VERSION",
    "CARD",
    "COMPARATORS",
    "EVIDENCE",
    "EVIDENCE_13",
    "EVAL_ITEMS",
    "EVAL_SAMPLE_SEED",
    "EXPECTED_TASK_LIST_SHA256",
    "HOSTED_ARCHIVE_NAME",
    "HOSTED_ARCHIVE_RUN_ID",
    "HOSTED_ARCHIVE_TRIGGER_COMMIT",
    "HOSTED_ARCHIVE_ZIPS",
    "HOSTED_BINDING_CORRECTION_COMMIT",
    "HOSTED_EVIDENCE_ROLE",
    "HOSTED_REPRODUCTION_THREADS",
    "LEGACY_SESSION_STARTS",
    "LEVEL",
    "MODEL_ARMS",
    "MODEL_FILE",
    "POWER",
    "PROFILES",
    "PROMPTS",
    "PROTOCOL",
    "REGISTERED_DECODING",
    "REGISTERED_EVIDENCE_ROLE",
    "RESAMPLES",
    "ROOT",
    "TESTS",
    "Row",
    "Violation",
    "arm_block",
    "audit_subset_block",
    "blind_mapping",
    "blinded_rows",
    "build",
    "card_bytes",
    "checkpoint_block",
    "comparison_test",
    "frame_block",
    "hosted_archive_accounting",
    "hosted_reproduction",
    "label_counts",
    "label_weight",
    "load_arm",
    "load_blind_mapping",
    "load_frame",
    "load_hosted_reproduction_arm",
    "main",
    "model_block",
    "pair_completeness",
    "predictions",
    "prevalence",
    "prompt_comparison",
    "published",
    "read_audit",
    "read_human_audit",
    "reconcile_sessions",
    "reconciliation_is_explicit",
    "render",
    "sample",
    "schema_sha",
    "score_predictions",
    "system_sha",
    "task_list_sha256",
    "weighted_losses",
    "weighted_mean",
    "write_blind_mapping",
    "write_cases",
    "x",
    "audit14",
]


def comparison_test(
    model: list[float], comparator: list[float], clusters: list[str], comparator_name: str
) -> dict[str, Any]:
    """Registered H13 comparison, with the protocol's live resample count injectable in tests."""
    return _comparison_test_impl(model, comparator, clusters, comparator_name, resamples=RESAMPLES)


def build(evidence: Path = EVIDENCE, evidence13: Path = EVIDENCE_13) -> dict[str, Any]:
    rows = sample(evidence13)
    eval_rows = load_frame("eval", evidence13)
    frame = prevalence(eval_rows)
    comparator_preds = {
        "flag_nothing": predictions(rows, x.flag_nothing),
        "schema_only": predictions(rows, x.schema_only),
    }
    comparator_blocks = {}
    for name, preds in comparator_preds.items():
        comparator_blocks[name] = {
            "balanced_sample": arm_block(rows, preds),
            "prevalence_weighted": {
                profile: weighted_mean(weighted_losses(rows, preds, profile, frame))
                for profile in PROFILES
            },
        }
    checkpoints: dict[str, Any] = {}
    models: dict[str, Any] = {}
    preds_by_arm: dict[str, list[list[Violation]]] = {}
    tests: dict[str, Any] = {}
    unmet: list[str] = []
    for name in MODEL_ARMS:
        loaded = load_arm(evidence / "eval" / name, name, rows)
        if loaded is None:
            unmet.append(f"model arm {name}: no finished, pinned completions file")
            partial = checkpoint_block(evidence / "eval" / name, rows, name)
            if partial is not None:
                checkpoints[name] = partial
            continue
        models[name], model_tests, preds_by_arm[name] = model_block(
            name, loaded[0], loaded[1], rows, comparator_preds, frame
        )
        hosted = hosted_reproduction(evidence, name, rows, loaded[1])
        models[name]["hosted_reproduction"] = hosted
        models[name]["hosted_reproduction_status"] = (
            "strict descriptive hosted reproduction admitted"
            if hosted is not None
            else (
                "no strict hosted artifact admitted; null does not mean no hosted measurement "
                "occurred, and hosted_run_accounting records any archived legacy artifacts"
            )
        )
        tests.update(model_tests)
    audit, joined, audit_unmet = read_audit(evidence, rows)
    human_result = _read_human_audit(evidence, rows, joined)
    human_audit = None if human_result is None else human_result[0]
    scoring_joined = joined
    if audit_unmet:
        unmet.append(audit_unmet)
    if human_result is None:
        if audit is not None:
            unmet.append(HUMAN_AUDIT_UNAVAILABLE)
        else:
            unmet.append("registered human audit: unavailable; no human labels file")
    else:
        scoring_joined = human_result[1]
        unmet.append(
            "registered human audit timing: a complete human audit is present, but its "
            "post-publication labels do not satisfy the frozen pre-scoring audit boundary"
        )
    audit_scoring = None
    if scoring_joined:
        audit_scoring = audit_subset_block(
            rows, scoring_joined, {**comparator_preds, **preds_by_arm}
        )
        if human_result is not None:
            audit_scoring["gold_source"] = (
                "post-publication human audit labels from "
                "evidence/external14/audit/human_labels.jsonl"
            )
    card: dict[str, Any] = {
        "alpha": ALPHA,
        "audit": audit,
        "checkpoints": checkpoints,
        "audit_scoring": audit_scoring,
        "comparators": comparator_blocks,
        "frame": {
            "eval": frame_block("eval", eval_rows, evidence13),
            "prevalence": frame,
        },
        "hosted_run_accounting": hosted_archive_accounting(evidence),
        "interval_level": round(LEVEL, 6),
        "label_source": (
            "the leaderboard checker, with a 50-row blinded agent audit beside it; the audit "
            "does not replace the registered gold labels and is not the registered human audit"
        ),
        "minimum_detectable_difference_method": (
            "normal approximation at power 0.8 over question-level paired differences; "
            "proctor_eval.stress12.detectable"
        ),
        "models": models,
        "prompt_comparison": prompt_comparison(rows, preds_by_arm, frame),
        "post_hoc_to": ["1.0.0", "1.1.0", "1.2.0", "1.3.0"],
        "power_for_detectable_difference": POWER,
        "protocol": PROTOCOL,
        "sample": {
            "items_limit": EVAL_ITEMS,
            "labels": label_counts(rows),
            "seed": EVAL_SAMPLE_SEED,
            "task_list_sha256": task_list_sha256(rows),
            "tasks": len(rows),
        },
        "sources": x.SOURCES,
        "tests": tests,
        "tests_in_family": TESTS,
        "unit": "question (item_id); intervals resample whole matched pairs",
        "unmet": unmet,
    }
    if human_audit is not None:
        card["label_source"] = (
            "the leaderboard checker, with a 50-row blinded historical agent audit and a "
            "separate post-publication human audit beside it; neither audit replaces the "
            "registered gold labels, and the late human audit is descriptive rather than a "
            "satisfaction of the frozen pre-scoring timing boundary"
        )
        card["human_audit"] = human_audit
    card["published"] = published(card)
    return card


def published(card: dict[str, Any]) -> dict[str, Any]:
    """Display figures the README may quote. Nothing here is input to a test."""
    out: dict[str, Any] = {
        "interval_level_percent": round(100 * card["interval_level"], 2),
        "sample_tasks": card["sample"]["tasks"],
        "tests": card["tests_in_family"],
    }
    frame = card["frame"]["prevalence"]
    out["frame_failed_rows"] = frame["failed_rows"]
    out["frame_rows"] = frame["rows"]
    out["frame_failed_rate"] = round(frame["failed_rate"], 4)
    for name, block in card["comparators"].items():
        for profile in PROFILES:
            out[f"{name}_{profile}_weighted"] = round(
                block["prevalence_weighted"][profile]["mean"], 4
            )
            out[f"{name}_{profile}_balanced"] = round(block["balanced_sample"][profile]["mean"], 4)
    for name, block in card["models"].items():
        out[f"{name}_parse_misses"] = block["parse_misses"]
        effort = block["manifest"].get("effort", {})
        for key in (
            "completion_tokens",
            "cpu_seconds",
            "gpu",
            "peak_rss_mb",
            "prompt_tokens",
            "usd",
            "wall_seconds",
        ):
            if key in effort:
                out[f"{name}_{key}"] = effort[key]
        for profile in PROFILES:
            out[f"{name}_{profile}_weighted"] = round(
                block["prevalence_weighted"][profile]["mean"], 4
            )
            for comparator in COMPARATORS:
                test = card["tests"][f"h13_{name}_{profile}_{comparator}"]
                prefix = f"h13_{name}_{profile}_{comparator}"
                for key in ("diff", "lo", "hi", "minimum_detectable_difference"):
                    out[f"{prefix}_{key}"] = round(test[key], 4)
        control = card["tests"][f"h14_{name}"]
        out[f"h14_{name}_failed_only"] = control["failed_only_flagged"]
        out[f"h14_{name}_passed_only"] = control["passed_only_flagged"]
    if card["audit"] is not None:
        out["audit_rows"] = card["audit"]["rows"]
        out["audit_exact_agree"] = card["audit"]["agreement_exact"]["agree"]
        out["audit_exact_clear"] = card["audit"]["agreement_exact"]["clear"]
        out["audit_exact_rate"] = card["audit"]["agreement_exact"]["rate"]
        out["audit_unclear"] = card["audit"]["unclear"]
    if card.get("human_audit") is not None:
        out["human_audit_exact_agree"] = card["human_audit"]["agreement_exact"]["agree"]
        out["human_audit_exact_clear"] = card["human_audit"]["agreement_exact"]["clear"]
        out["human_audit_exact_rate"] = card["human_audit"]["agreement_exact"]["rate"]
    return out


def render(card: dict[str, Any]) -> str:
    return card_bytes(card).decode()


def write_cases(evidence: Path = EVIDENCE, evidence13: Path = EVIDENCE_13) -> Path:
    return audit14.write_cases(evidence, audit14.audit_rows(sample(evidence13)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.external14")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("card")
    sub.add_parser("check")
    sub.add_parser("write-cases")
    pin = sub.add_parser("pin")
    pin.add_argument("arm", choices=tuple(MODEL_ARMS))
    dump = sub.add_parser("dump")
    dump.add_argument(
        "--blind",
        action="store_true",
        help="export opaque blind ids and omit labels, item ids and generator names",
    )
    dump.add_argument(
        "--map-out", type=Path, help="private blind scoring map, outside the repository"
    )
    score = sub.add_parser("score")
    score.add_argument("path", type=Path)
    score.add_argument("--blind-map", type=Path, help="private mapping written by dump --blind")
    args = parser.parse_args(argv)
    if args.command == "pin":
        url = f"https://huggingface.co/{MODEL_FILE['repo']}/resolve/{MODEL_FILE['revision']}/{MODEL_FILE['file']}"
        print(f"{url} {MODEL_FILE['file_sha256']}")
        return
    if args.command == "write-cases":
        print(write_cases())
        return
    if args.command == "score":
        scored = score_predictions(args.path, blind_map=args.blind_map)
        print(json.dumps(scored, indent=2, sort_keys=True))
        return
    if args.command == "dump":
        rows = sample()
        if args.blind:
            if args.map_out is None:
                parser.error("dump --blind requires --map-out outside the repository")
            write_blind_mapping(args.map_out, rows)
            for blind_id, (item, trace) in blinded_rows(rows):
                row = {
                    "call": trace["call"],
                    "request": item["question"],
                    "task_id": blind_id,
                    "tools": item["tools"],
                }
                print(json.dumps(row, sort_keys=True))
            return
        for item, trace in rows:
            row = {
                "call": trace["call"],
                "generator": trace["generator"],
                "label": trace["label"],
                "request": item["question"],
                "task_id": trace["trace_id"],
                "tools": item["tools"],
            }
            print(json.dumps(row, sort_keys=True))
        return
    want = card_bytes(build())
    if args.command == "card":
        CARD.write_bytes(want)
        print(f"wrote {CARD.name}")
        return
    failure = compare_only(CARD, want)
    if failure is not None:
        print(failure, file=sys.stderr)
        raise SystemExit(1)
    print(f"{CARD.name} regenerates byte for byte")


if __name__ == "__main__":
    main()
