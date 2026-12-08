"""REAL-0 operational readiness/rejection harness.

The harness uses only synthetic program-generated canaries.  Its verdict certifies
or rejects mechanical readiness of the artifact/decode/tournament machinery.  It
is not benchmark validation and not scientific evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from proctor_eval.real0.artifacts import (
    ArtifactRejection,
    assert_exact_key_sets,
    canonical_bytes,
    load_artifact,
    sha256_bytes,
    single_jsonl_rows,
    write_artifact,
)
from proctor_eval.real0.decode import Decoder, decode_bytes_isolated
from proctor_eval.real0.power import (
    compute_gate,
    fixture_cpu_projection,
    power_gate,
    synthetic_power_fixture,
)
from proctor_eval.real0.schema import (
    forbidden_key_paths,
    validate_completion_row,
    validate_label_row,
    validate_linkage_row,
)
from proctor_eval.real0.tournament import tournament_bytes

PROHIBITED_CLAIM_TERMS = (
    "accuracy",
    "external validation",
    "external validity",
    "external_validation",
    "external_validity",
    "recall",
    "saving",
    "savings",
    "semantic",
)

VERDICTS = {"READY", "NOT_READY", "INFEASIBLE_COMPUTE", "INSTRUMENT_INVALID"}


def _contains_prohibited_term(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            _contains_prohibited_term(key) or _contains_prohibited_term(child)
            for key, child in value.items()
        )
    if isinstance(value, list):
        return any(_contains_prohibited_term(child) for child in value)
    if isinstance(value, str):
        lowered = value.lower().replace("-", "_")
        return any(term in lowered for term in PROHIBITED_CLAIM_TERMS)
    return False


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"detail": detail, "name": name, "passed": passed}


def _load_decode_inputs(corpus_root: Path) -> tuple[list[dict[str, Any]], str]:
    inputs_artifact = load_artifact(corpus_root / "decode_inputs", "real0.decode_inputs")
    # Detailed input validation happens in the purity check so the exact impure
    # key path is preserved in the structured card.
    inputs = single_jsonl_rows(inputs_artifact, "decode_inputs.jsonl", lambda row: [])
    return inputs, inputs_artifact.manifest_sha256


def _load_scoring_artifacts(
    corpus_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    labels_artifact = load_artifact(corpus_root / "labels", "real0.labels")
    linkage_artifact = load_artifact(corpus_root / "linkage", "real0.linkage")
    labels = single_jsonl_rows(labels_artifact, "labels.jsonl", validate_label_row)
    linkage = single_jsonl_rows(linkage_artifact, "linkage.jsonl", validate_linkage_row)
    hashes = {
        "labels": labels_artifact.manifest_sha256,
        "linkage": linkage_artifact.manifest_sha256,
    }
    return labels, linkage, hashes


def run_readiness(
    corpus_root: Path,
    out_root: Path,
    decoder: Decoder | None = None,
    power_differences: list[float] | None = None,
    projected_cpu_hours: float | None = None,
    throughput_calibration: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run the synthetic operational harness and write a deterministic card."""

    corpus_root = Path(corpus_root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=False)
    checks: list[dict[str, Any]] = []
    instrument_invalid = False
    artifact_hashes: dict[str, str] = {}
    inputs: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    linkage: list[dict[str, Any]] = []
    completion_data = b""
    tournament_data = b""

    try:
        inputs, input_manifest_hash = _load_decode_inputs(corpus_root)
        artifact_hashes["decode_inputs"] = input_manifest_hash
        checks.append(_check("strict_artifact_admission", True, "decode-input artifact admitted"))
    except ArtifactRejection as exc:
        instrument_invalid = True
        checks.append(_check("strict_artifact_admission", False, str(exc)))

    if inputs:
        impure = []
        structural = []
        from proctor_eval.real0.schema import validate_decode_input

        for row in inputs:
            impure.extend(forbidden_key_paths(row))
            structural.extend(validate_decode_input(row))
        pure = not impure and not structural
        checks.append(
            _check(
                "decode_input_lexical_shape_admission",
                pure,
                "no denylisted key spelling or frozen-envelope violation detected; "
                "lexical scanning cannot prove meaning-based absence"
                if pure
                else "; ".join(sorted(set(impure + structural))),
            )
        )
        instrument_invalid = instrument_invalid or not pure

    if inputs and not instrument_invalid:
        try:
            first = decode_bytes_isolated(inputs, decoder=decoder)
            second = decode_bytes_isolated(inputs, decoder=decoder)
            same = first == second
            checks.append(
                _check(
                    "decode_bitwise_rerun",
                    same,
                    "exact rerun bytes identical" if same else "exact rerun bytes differ",
                )
            )
            instrument_invalid = instrument_invalid or not same
            completion_data = first
            write_artifact(
                out_root / "completions", "real0.completions", {"completions.jsonl": first}
            )
            completion_artifact = load_artifact(out_root / "completions", "real0.completions")
            completions = single_jsonl_rows(
                completion_artifact, "completions.jsonl", validate_completion_row
            )
            assert_exact_key_sets(inputs, completions, "opaque_id", "decode_inputs", "completions")
            artifact_hashes["completions"] = completion_artifact.manifest_sha256
            checks.append(
                _check("completion_strict_join", True, "completion keys exactly cover inputs")
            )
            checks.append(
                _check(
                    "decode_lane_label_separation",
                    True,
                    "parent-ordering only: labels and linkage were unopened by the parent "
                    "until completion admission finished; the unsandboxed child can still "
                    "read files",
                )
            )
            checks.append(
                _check(
                    "completion_scoring_boundary",
                    True,
                    "completions are shape, join, and reproducibility checked but are not "
                    "consumed by the tournament or scored",
                )
            )
        except (ArtifactRejection, ValueError) as exc:
            instrument_invalid = True
            checks.append(_check("completion_strict_join", False, str(exc)))

    if inputs and completion_data:
        try:
            labels, linkage, scoring_hashes = _load_scoring_artifacts(corpus_root)
            artifact_hashes.update(scoring_hashes)
            assert_exact_key_sets(inputs, labels, "opaque_id", "decode_inputs", "labels")
            assert_exact_key_sets(inputs, linkage, "opaque_id", "decode_inputs", "linkage")
            checks.append(
                _check(
                    "scoring_artifact_admission",
                    True,
                    "label and linkage artifacts admitted after completion admission",
                )
            )
        except ArtifactRejection as exc:
            instrument_invalid = True
            checks.append(_check("scoring_artifact_admission", False, str(exc)))

    if inputs and labels and linkage and not instrument_invalid:
        try:
            first = tournament_bytes(inputs, labels, linkage)
            second = tournament_bytes(inputs, labels, linkage)
            same = first == second
            tournament_data = first
            checks.append(
                _check(
                    "comparator_freeze_bitwise_rerun",
                    same,
                    "tournament bytes identical" if same else "tournament bytes differ",
                )
            )
            instrument_invalid = instrument_invalid or not same
            tournament_json = json.loads(first.decode("utf-8"))
            comparator_ids = {row["comparator_id"] for row in tournament_json["comparators"]}
            constants = {"flag_everything", "flag_nothing"}.issubset(comparator_ids)
            checks.append(
                _check(
                    "constant_comparators_in_tournament",
                    constants,
                    "both constant floors are tournament participants"
                    if constants
                    else "a constant floor is absent",
                )
            )
            instrument_invalid = instrument_invalid or not constants
        except (ArtifactRejection, ValueError) as exc:
            instrument_invalid = True
            checks.append(_check("comparator_tournament", False, str(exc)))

    differences = synthetic_power_fixture() if power_differences is None else power_differences
    power = power_gate(differences, minimum_important_difference=1.0)
    power_passed = power.status == "POWER_GATE_PASS"
    checks.append(_check("power_gate", power_passed, power.reason))

    if projected_cpu_hours is None:
        projected_cpu_hours = fixture_cpu_projection(len(inputs), 900.0, 120.0)
    compute = compute_gate(projected_cpu_hours)
    compute_passed = compute.status == "COMPUTE_GATE_PASS"
    checks.append(_check("compute_gate", compute_passed, compute.reason))

    if instrument_invalid:
        verdict = "INSTRUMENT_INVALID"
    elif not compute_passed:
        verdict = "INFEASIBLE_COMPUTE"
    elif not power_passed or any(not item["passed"] for item in checks):
        verdict = "NOT_READY"
    else:
        verdict = "READY"
    if verdict not in VERDICTS:
        raise AssertionError("readiness card verdict escaped the frozen enum")

    calibration = throughput_calibration or {
        "rationale": (
            "omitted: no pinned local inference artifact is present, the disk preflight for one "
            "is not met, and a synthetic fixed-program timing would measure only this harness"
        ),
        "status": "omitted",
    }
    tournament_block: dict[str, Any] = {"status": "not_run"}
    if tournament_data:
        parsed = json.loads(tournament_data.decode("utf-8"))
        tournament_block = {
            "champions": parsed["champions"],
            "comparator_count": parsed["comparator_count"],
            "fold_counts": parsed["fold_counts"],
            "freeze_sha256": parsed["freeze_sha256"],
            "seed": parsed["seed"],
            "status": "frozen",
        }

    card = {
        "artifact_manifest_sha256": artifact_hashes,
        "checks": checks,
        "compute_gate": {
            "cap_cpu_hours": compute.cap_cpu_hours,
            "projected_cpu_hours": compute.projected_cpu_hours,
            "status": compute.status,
        },
        "comparator_freeze": tournament_block,
        "event_count": len(inputs),
        "nonclaims": [
            "synthetic program-generated canaries only",
            "no detection-quality inference",
            "no real-population transport",
            "no deployment-economics inference",
            "artifact admission does not prove non-inspection",
            "label separation is parent-ordering only rather than sandboxing",
            "completions are shape, join, and reproducibility checked but not scored",
            "the decode-input scan is lexical and envelope-bound rather than proof of "
            "meaning-based absence",
        ],
        "power_gate": {
            "distinct_difference_count": power.distinct_difference_count,
            "minimum_required_sessions": power.minimum_required_sessions,
            "off_modal_difference_count": power.off_modal_difference_count,
            "required_sessions": power.required_sessions,
            "status": power.status,
            "variance_upper": power.variance_upper,
        },
        "schema": "proctor.real0.readiness-card.v1",
        "scope": "operational readiness and rejection only",
        "throughput_calibration": calibration,
        "verdict": verdict,
    }
    if _contains_prohibited_term(card):
        card["checks"].append(
            _check("claim_language_boundary", False, "prohibited claim term present in card draft")
        )
        card["verdict"] = "INSTRUMENT_INVALID"
    else:
        card["checks"].append(
            _check("claim_language_boundary", True, "prohibited claim terms absent")
        )
    if completion_data:
        completion_hash_path = out_root / "completions.jsonl.sha256"
        completion_hash_path.write_text(sha256_bytes(completion_data) + "\n", encoding="utf-8")
        completion_hash_path.chmod(0o644)
    if tournament_data:
        tournament_path = out_root / "comparator_freeze.json"
        tournament_path.write_bytes(tournament_data)
        tournament_path.chmod(0o644)
    card_bytes = canonical_bytes(card)
    card_path = out_root / "readiness_card.json"
    card_path.write_bytes(card_bytes)
    card_path.chmod(0o644)
    return card


def readiness_card_bytes(card: dict[str, Any]) -> bytes:
    return canonical_bytes(card)
