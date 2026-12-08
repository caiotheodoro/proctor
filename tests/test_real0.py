"""Adversarial tests for the REAL-0 operational readiness/rejection harness."""

from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path

import pytest
from proctor_eval.real0.artifacts import (
    ArtifactRejection,
    assert_disjoint_key_sets,
    assert_exact_key_sets,
    canonical_bytes,
    load_artifact,
    sha256_bytes,
    single_jsonl_rows,
)
from proctor_eval.real0.canaries import corpus_files, generate_corpus, generate_rows
from proctor_eval.real0.decode import decode_bytes
from proctor_eval.real0.harness import VERDICTS, run_readiness
from proctor_eval.real0.power import compute_gate, power_gate, required_session_count
from proctor_eval.real0.schema import (
    forbidden_key_paths,
    validate_completion_row,
    validate_decode_input,
)
from proctor_eval.real0.tournament import tournament_bytes, tournament_result


def _corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    generate_corpus(root)
    return root


def _run(corpus: Path, tmp_path: Path, **kwargs):
    return run_readiness(corpus, tmp_path / "run", **kwargs)


def _manifest(root: Path) -> dict:
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def _write_manifest(root: Path, manifest: dict) -> None:
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")


def _rewrite_decode_rows(corpus: Path, rows: list[dict]) -> None:
    _rewrite_decode_bytes(corpus, b"".join(canonical_bytes(row) for row in rows))


def _rewrite_decode_bytes(corpus: Path, data: bytes) -> None:
    root = corpus / "decode_inputs"
    (root / "decode_inputs.jsonl").write_bytes(data)
    manifest = _manifest(root)
    for entry in manifest["files"]:
        if entry["path"] == "decode_inputs.jsonl":
            entry["bytes"] = len(data)
            entry["sha256"] = sha256_bytes(data)
    for entry in manifest["log"]:
        if entry["path"] == "decode_inputs.jsonl":
            entry["bytes"] = len(data)
            entry["sha256"] = sha256_bytes(data)
    _write_manifest(root, manifest)


def _load_decode_rows(corpus: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (corpus / "decode_inputs" / "decode_inputs.jsonl").read_text().splitlines()
    ]


def test_generated_decode_inputs_are_pure_and_labels_are_separate() -> None:
    inputs, labels, linkage = generate_rows()
    assert len(inputs) == len(labels) == len(linkage) == 40
    for row in inputs:
        assert validate_decode_input(row) == []
        assert forbidden_key_paths(row) == []
    assert all("violations" in row for row in labels)
    assert all("violations" not in row for row in inputs)
    assert all("cluster_id" not in row for row in inputs)
    assert len({row["opaque_id"] for row in inputs}) == 40


def test_canary_frame_generation_is_byte_identical(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    generate_corpus(first)
    generate_corpus(second)
    assert corpus_files(first) == corpus_files(second)


def test_clean_harness_is_ready_and_cards_are_byte_identical(tmp_path: Path) -> None:
    corpus_a = _corpus(tmp_path / "a")
    corpus_b = _corpus(tmp_path / "b")
    card_a = _run(corpus_a, tmp_path / "a")
    card_b = _run(corpus_b, tmp_path / "b")
    assert card_a["verdict"] == card_b["verdict"] == "READY"
    assert (tmp_path / "a/run/readiness_card.json").read_bytes() == (
        tmp_path / "b/run/readiness_card.json"
    ).read_bytes()
    assert (tmp_path / "a/run/completions/completions.jsonl").read_bytes() == (
        tmp_path / "b/run/completions/completions.jsonl"
    ).read_bytes()


@pytest.mark.parametrize(
    ("path", "key"),
    [
        ((), "labels"),
        (("pre_call_context", "environment_state"), "session_id"),
        (("pre_call_context",), "generator"),
        (("agent_output",), "post_outcome"),
        (("agent_output",), "tool_result"),
    ],
)
def test_decode_input_rejects_nested_scoring_side_impurity(path: tuple[str, ...], key: str) -> None:
    row = copy.deepcopy(generate_rows()[0][0])
    target = row
    for part in path:
        target = target[part]
    target[key] = "impure"
    errors = validate_decode_input(row)
    assert any("forbidden decode-input field" in error for error in errors)
    assert forbidden_key_paths(row)


def test_decode_input_rejects_impurity_inside_parseable_agent_output() -> None:
    row = copy.deepcopy(generate_rows()[0][0])
    row["agent_output"]["raw"] = json.dumps(
        {"calls": [], "metadata": {"session_id": "hidden-in-output"}}
    )
    errors = validate_decode_input(row)
    assert any("agent_output.raw" in error and "session_id" in error for error in errors)


def test_decode_input_rejects_missing_foreign_and_nonopaque_fields() -> None:
    row = copy.deepcopy(generate_rows()[0][0])
    del row["tool_schemas"]
    row["foreign"] = True
    row["opaque_id"] = "session-7-generator-x"
    errors = validate_decode_input(row)
    assert any("missing keys" in error for error in errors)
    assert any("foreign keys" in error for error in errors)
    assert any("opaque-format" in error for error in errors)


def test_strict_loader_rejects_mutated_artifact(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    target = corpus / "decode_inputs" / "decode_inputs.jsonl"
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ArtifactRejection, match="mutated artifact"):
        load_artifact(corpus / "decode_inputs", "real0.decode_inputs")


def test_strict_loader_rejects_missing_artifact(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    (corpus / "labels" / "labels.jsonl").unlink()
    with pytest.raises(ArtifactRejection, match="missing artifact file"):
        load_artifact(corpus / "labels", "real0.labels")


def test_strict_loader_rejects_foreign_unlogged_file(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    (corpus / "labels" / "foreign.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ArtifactRejection, match="foreign unlogged artifact"):
        load_artifact(corpus / "labels", "real0.labels")


def test_strict_loader_rejects_symlinked_artifact_file(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    target = corpus / "labels" / "labels.jsonl"
    original = target.read_bytes()
    target.unlink()
    target.symlink_to((corpus / "decode_inputs" / "decode_inputs.jsonl").resolve())
    assert target.is_symlink()
    with pytest.raises(ArtifactRejection, match="symlink"):
        load_artifact(corpus / "labels", "real0.labels")
    target.unlink()
    target.write_bytes(original)


def test_strict_loader_rejects_manifest_file_not_in_write_log(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    root = corpus / "labels"
    manifest = _manifest(root)
    manifest["log"] = []
    _write_manifest(root, manifest)
    with pytest.raises(ArtifactRejection, match="unlogged artifact"):
        load_artifact(root, "real0.labels")


def test_strict_loader_rejects_overlapping_manifest_entries(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    root = corpus / "labels"
    manifest = _manifest(root)
    manifest["files"].append(dict(manifest["files"][0]))
    _write_manifest(root, manifest)
    with pytest.raises(ArtifactRejection, match="overlapping manifest"):
        load_artifact(root, "real0.labels")


def test_strict_loader_rejects_overlapping_write_log_entries(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    root = corpus / "labels"
    manifest = _manifest(root)
    manifest["log"].append(dict(manifest["log"][0]))
    _write_manifest(root, manifest)
    with pytest.raises(ArtifactRejection, match="overlapping write-log"):
        load_artifact(root, "real0.labels")


def test_strict_loader_rejects_path_escape_as_foreign(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    root = corpus / "labels"
    manifest = _manifest(root)
    manifest["files"][0]["path"] = "../labels.jsonl"
    manifest["log"][0]["path"] = "../labels.jsonl"
    _write_manifest(root, manifest)
    with pytest.raises(ArtifactRejection, match="foreign|escaping"):
        load_artifact(root, "real0.labels")


def test_strict_loader_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    root = corpus / "labels"
    text = (root / "manifest.json").read_text(encoding="utf-8")
    duplicated = text.replace(
        '"artifact_kind":"real0.labels"',
        '"artifact_kind":"real0.labels","artifact_kind":"real0.labels"',
        1,
    )
    (root / "manifest.json").write_text(duplicated, encoding="utf-8")
    with pytest.raises(ArtifactRejection, match="duplicate JSON object key"):
        load_artifact(root, "real0.labels")


def test_strict_jsonl_rejects_duplicate_row_keys(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    rows = _load_decode_rows(corpus)
    first = json.dumps(rows[0], sort_keys=True, separators=(",", ":"))
    duplicated = first.replace('"agent_output"', '"agent_output":{},"agent_output"', 1)
    rest = b"".join(canonical_bytes(row) for row in rows[1:])
    _rewrite_decode_bytes(corpus, duplicated.encode() + b"\n" + rest)
    artifact = load_artifact(corpus / "decode_inputs", "real0.decode_inputs")
    with pytest.raises(ArtifactRejection, match="duplicate JSON object key"):
        single_jsonl_rows(artifact, "decode_inputs.jsonl", validate_decode_input)


def test_disjoint_artifact_part_check_rejects_overlapping_opaque_ids() -> None:
    row = {"opaque_id": "r0_" + "0" * 64}
    with pytest.raises(ArtifactRejection, match="overlapping artifacts"):
        assert_disjoint_key_sets([("part-a", [row]), ("part-b", [row])], "opaque_id")


def test_exact_join_rejects_missing_and_foreign_keys() -> None:
    rows, labels, _linkage = generate_rows()
    with pytest.raises(ArtifactRejection, match="key mismatch"):
        assert_exact_key_sets(rows[:-1], labels, "opaque_id", "decode_inputs", "labels")
    foreign = copy.deepcopy(labels)
    foreign[0] = dict(foreign[0], opaque_id="r0_" + "f" * 64)
    with pytest.raises(ArtifactRejection, match="key mismatch"):
        assert_exact_key_sets(rows, foreign, "opaque_id", "decode_inputs", "labels")


def test_deterministic_decoder_exact_rerun_is_byte_identical() -> None:
    rows, _labels, _linkage = generate_rows()
    first = decode_bytes(rows)
    second = decode_bytes(rows)
    assert first == second
    assert b"proctor.real0.completion.v1" in first


def test_decoder_refuses_impure_input_before_decode() -> None:
    rows, _labels, _linkage = generate_rows()
    rows[0]["session_id"] = "leak"
    with pytest.raises(ValueError, match="failed admission"):
        decode_bytes(rows)


def test_nondeterministic_decode_fails_closed_as_instrument_invalid(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)

    def unstable_decoder(row: dict) -> dict:
        return {"nonce": uuid.uuid4().hex, "violations": []}

    card = _run(corpus, tmp_path, decoder=unstable_decoder)
    assert card["verdict"] == "INSTRUMENT_INVALID"
    check = next(item for item in card["checks"] if item["name"] == "decode_bitwise_rerun")
    assert check["passed"] is False


def test_impure_decode_input_fails_closed_as_instrument_invalid(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    rows = _load_decode_rows(corpus)
    rows[0]["pre_call_context"]["environment_state"]["session_id"] = "synthetic-leak"
    _rewrite_decode_rows(corpus, rows)
    card = _run(corpus, tmp_path)
    assert card["verdict"] == "INSTRUMENT_INVALID"
    check = next(item for item in card["checks"] if item["name"] == "decode_input_purity")
    assert check["passed"] is False
    assert "session_id" in check["detail"]


def test_power_gate_accepts_a_valid_injected_fixture() -> None:
    differences = [-1.0 + (index % 5) * 0.1 for index in range(120)]
    decision = power_gate(differences, minimum_important_difference=1.0)
    assert decision.status == "POWER_GATE_PASS"
    assert decision.required_sessions is not None and decision.required_sessions <= 280
    assert required_session_count(1.0, 1.0) == 14


def test_power_gate_fires_on_injected_high_variance_underpowered_fixture() -> None:
    differences = [100.0 if index % 2 else -100.0 for index in range(120)]
    decision = power_gate(differences, minimum_important_difference=0.1)
    assert decision.status == "INFEASIBLE_UNDERPOWERED"
    assert decision.required_sessions is not None and decision.required_sessions > 280


def test_power_gate_fires_on_too_few_sessions_or_nonconstant_sessions() -> None:
    assert power_gate([1.0] * 99, 1.0).status == "INFEASIBLE_UNDERPOWERED"
    assert power_gate([0.0] * 120, 1.0).status == "INFEASIBLE_UNDERPOWERED"


def test_compute_gate_fires_on_injected_overbudget_fixture() -> None:
    decision = compute_gate(240.01, cap_cpu_hours=240.0)
    assert decision.status == "INFEASIBLE_COMPUTE"
    assert compute_gate(240.0, cap_cpu_hours=240.0).status == "COMPUTE_GATE_PASS"


def test_harness_power_stop_produces_not_ready(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    differences = [100.0 if index % 2 else -100.0 for index in range(120)]
    card = _run(corpus, tmp_path, power_differences=differences)
    assert card["verdict"] == "NOT_READY"
    assert card["power_gate"]["status"] == "INFEASIBLE_UNDERPOWERED"


def test_harness_compute_stop_produces_infeasible_compute(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    card = _run(corpus, tmp_path, projected_cpu_hours=999.0)
    assert card["verdict"] == "INFEASIBLE_COMPUTE"
    assert card["compute_gate"]["status"] == "INFEASIBLE_COMPUTE"


def test_mutated_corpus_fails_closed_as_instrument_invalid(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    target = corpus / "labels" / "labels.jsonl"
    target.write_bytes(target.read_bytes() + b"\n")
    card = _run(corpus, tmp_path)
    assert card["verdict"] == "INSTRUMENT_INVALID"


def test_tournament_includes_constant_floors_and_is_deterministic() -> None:
    rows, labels, linkage = generate_rows()
    first = tournament_bytes(rows, labels, linkage)
    second = tournament_bytes(rows, labels, linkage)
    assert first == second
    result = json.loads(first)
    comparator_ids = {row["comparator_id"] for row in result["comparators"]}
    assert {"flag_everything", "flag_nothing"}.issubset(comparator_ids)
    assert result["seed"] == 91008
    assert set(result["champions"]) == {"r_0.2", "r_5"}


def test_constants_are_eligible_champions_not_excluded_from_selection() -> None:
    rows, labels, linkage = generate_rows()
    clean_labels = [dict(row, violations=[]) for row in labels]
    clean = tournament_result(rows, clean_labels, linkage)
    assert clean["champions"]["r_5"] == "flag_nothing"

    all_violations = [
        dict(
            row,
            violations=[
                "argument_mismatch",
                "malformed_or_schema_break",
                "wrong_or_missing_tool",
            ],
        )
        for row in labels
    ]
    everything = tournament_result(rows, all_violations, linkage)
    assert everything["champions"]["r_5"] == "flag_everything"


def test_tournament_rejects_overlapping_linkage_rows() -> None:
    rows, labels, linkage = generate_rows()
    linkage.append(dict(linkage[0]))
    with pytest.raises(ArtifactRejection, match="overlapping rows|key mismatch"):
        tournament_bytes(rows, labels, linkage)


def test_completion_schema_rejects_foreign_missing_and_unknown_violation() -> None:
    valid = {
        "completion": {"violations": []},
        "decoder_id": "synthetic-fixed-program-v1",
        "opaque_id": "r0_" + "0" * 64,
        "schema": "proctor.real0.completion.v1",
    }
    assert validate_completion_row(valid) == []
    foreign = dict(valid, completion={"violations": [], "label": "x"})
    assert validate_completion_row(foreign)
    missing = dict(valid)
    del missing["decoder_id"]
    assert validate_completion_row(missing)
    unknown = dict(valid, completion={"violations": ["not-a-class"]})
    assert validate_completion_row(unknown)


def test_card_verdict_enum_and_claim_boundary(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    card = _run(corpus, tmp_path)
    assert VERDICTS == {"READY", "NOT_READY", "INFEASIBLE_COMPUTE", "INSTRUMENT_INVALID"}
    assert card["verdict"] in VERDICTS
    text = (tmp_path / "run/readiness_card.json").read_text(encoding="utf-8").lower()
    for term in ("accuracy", "recall", "savings", "semantic", "external validation"):
        assert term not in text
    assert card["throughput_calibration"]["status"] == "omitted"
    assert "cost feasibility" not in text or "detection" not in text
