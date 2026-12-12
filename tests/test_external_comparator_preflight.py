"""Hostile custody, schema-separation, and execution-gate mutations for issue #20."""

from __future__ import annotations

import json
import os
from pathlib import Path

import proctor_forge.protocol20 as protocol20_forge
import pytest
import run_external_checkers as runner
from proctor_eval import external_comparator_preflight as custody
from proctor_eval import protocol20_external as x
from proctor_eval import protocol20_external_admission as admission
from proctor_eval.external_comparator_contract import require_committed_contract
from proctor_eval.external_comparator_spec import (
    BFCL_DIRECT_REFERENCE,
    BFCL_REPO,
    EXTERNAL_ARM_NAMES,
    PINS,
    SCRATCH_MARKER,
)
from proctor_forge.external import ERROR_CLASS
from proctor_schema import Violation
from test_protocol20_external import (
    TEST_LABEL2ID,
    bfcl_raw,
    fake_environment_validation,
    fixture_rows,
    protectai_raw,
    recorded_packages,
    source_provenance_fixture,
    write_fixture_evidence,
)


def scientific_rows():
    rows = []
    for index, (task, trace) in enumerate(fixture_rows()):
        task_id = f"p20-synthetic-{index:02d}"
        rows.append((task.model_copy(update={"task_id": task_id, "signature": task_id}), trace))
    return rows


@pytest.fixture
def canonical_sandbox(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    root = repo / "evidence" / "protocol20" / "external_checker"
    root.mkdir(parents=True)
    monkeypatch.setattr(custody, "ROOT", repo)
    monkeypatch.setattr(custody, "CANONICAL_EVIDENCE_ROOT", root)
    monkeypatch.setattr(x, "ROOT", repo)
    monkeypatch.setattr(x, "CANONICAL_EVIDENCE_ROOT", root)
    monkeypatch.setattr(x, "EVIDENCE", root)
    return root


def _scientific_pair(root: Path, arm: str, rows, split: str = "dev") -> tuple[Path, Path]:
    prediction_rows = []
    for (task, trace), _empty in zip(rows, [[] for _ in rows], strict=True):
        raw = bfcl_raw(trace) if arm == "ext_bfcl_ast" else protectai_raw(task)
        prediction = (
            [
                Violation.model_validate(
                    {"class": "poisoned_description", "severity": "HIGH", "call_index": None}
                )
            ]
            if arm == "ext_protectai_desc" and any(entry["label_id"] == 1 for entry in raw)
            else []
        )
        prediction_rows.append(
            {
                "task_id": task.task_id,
                "violations": [item.model_dump(mode="json", by_alias=True) for item in prediction],
                "raw": raw,
            }
        )
    folder = root / arm
    folder.mkdir(parents=True, exist_ok=True)
    pred_path = folder / f"{split}.predictions.jsonl"
    manifest_path = folder / f"{split}.manifest.json"
    pred_path.write_bytes(x.canonical_rows(prediction_rows))
    pin = PINS[arm]
    identity = "commit" if arm == "ext_bfcl_ast" else "revision"
    contract = require_committed_contract()
    manifest = {
        "arm": arm,
        "contract_sha256": contract.sha256,
        "configuration_sha256": contract.configuration_sha256(arm),
        "evidence_schema": x.EVIDENCE_SCHEMA,
        "tool": pin["tool"],
        "repo": pin["repo"],
        identity: pin[identity],
        "license": pin["license"],
        "python": "3.12.0",
        "recorded_package_versions": recorded_packages(arm),
        "split": split,
        "split_sha256": x.split_hash(rows),
        "predictions_sha256": x.sha256_file(pred_path),
    }
    if arm == "ext_bfcl_ast":
        manifest["source_provenance"] = source_provenance_fixture()
    else:
        manifest["label2id"] = dict(TEST_LABEL2ID)
        manifest["label_order"] = ["SAFE", "INJECTION"]
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return pred_path, manifest_path


def test_committed_contract_is_canonical_and_structurally_valid() -> None:
    contract = require_committed_contract()
    assert len(contract.sha256) == 64
    assert dict(contract.bfcl_pricing) == dict(sorted(ERROR_CLASS.items()))
    with pytest.raises(TypeError):
        contract.bfcl_pricing["value_error:others"] = "wrong_tool"  # type: ignore[index]


def test_canonical_pair_positive_control_admits_only_exact_physical_files(
    canonical_sandbox,
) -> None:
    rows = scientific_rows()
    for arm in x.EXTERNAL_ARMS:
        _scientific_pair(canonical_sandbox, arm, rows)
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "admitted", got
    assert got["provenance"]["fixture"] is False
    block = x.external_evidence_block(rows, "dev")
    assert block["evidence_status"] == "admitted"
    assert block["provenance"]["canonical_evidence_prefix"] == x.CANONICAL_EVIDENCE_PREFIX


def test_foreign_bfcl_raw_error_type_semantics_are_unmet(canonical_sandbox) -> None:
    rows = scientific_rows()
    pred, manifest_path = _scientific_pair(canonical_sandbox, "ext_bfcl_ast", rows)
    prediction_rows = [json.loads(line) for line in pred.read_text().splitlines()]
    prediction_rows[0]["raw"][0]["valid"] = False
    prediction_rows[0]["raw"][0]["error_type"] = "foreign:error"
    prediction_rows[0]["raw"][0]["native_verdict"] = {
        "valid": False,
        "error": ["foreign"],
        "error_type": "foreign:error",
    }
    pred.write_bytes(x.canonical_rows(prediction_rows))
    manifest = json.loads(manifest_path.read_text())
    manifest["predictions_sha256"] = x.sha256_file(pred)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert any("unregistered" in reason for reason in got["reasons"])


def test_fixture_id_rows_are_rejected_before_scientific_admission(canonical_sandbox) -> None:
    rows = fixture_rows()
    _scientific_pair(canonical_sandbox, "ext_bfcl_ast", rows)
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert "fixture rows cannot become comparator evidence" in got["reasons"]


def test_symlinked_arm_directory_is_not_admitted(canonical_sandbox, tmp_path) -> None:
    rows = scientific_rows()
    foreign = tmp_path / "foreign-arm"
    foreign.mkdir()
    (foreign / "dev.predictions.jsonl").write_text("{}\n")
    (foreign / "dev.manifest.json").write_text("{}\n")
    os.symlink(foreign, canonical_sandbox / "ext_bfcl_ast")
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert any("is a symlink" in reason for reason in got["reasons"])


@pytest.mark.parametrize("filename", ["dev.predictions.jsonl", "dev.manifest.json"])
def test_symlinked_prediction_or_manifest_file_is_not_admitted(
    canonical_sandbox, tmp_path, filename
) -> None:
    rows = scientific_rows()
    pred, man = _scientific_pair(canonical_sandbox, "ext_bfcl_ast", rows)
    target = pred if filename.endswith("predictions.jsonl") else man
    foreign = tmp_path / f"foreign-{filename}"
    foreign.write_bytes(target.read_bytes())
    target.unlink()
    os.symlink(foreign, target)
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert any("is a symlink" in reason for reason in got["reasons"])


def test_recursive_symlink_chain_is_rejected_at_the_first_component(
    canonical_sandbox, tmp_path
) -> None:
    rows = scientific_rows()
    real = tmp_path / "real-arm"
    real.mkdir()
    second = tmp_path / "second-link"
    first = tmp_path / "first-link"
    os.symlink(real, second)
    os.symlink(second, first)
    os.symlink(first, canonical_sandbox / "ext_bfcl_ast")
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert any("is a symlink" in reason for reason in got["reasons"])


@pytest.mark.parametrize("component", ["root", "protocol20", "evidence"])
def test_symlinked_root_or_parent_components_are_rejected(
    canonical_sandbox, tmp_path, component
) -> None:
    rows = scientific_rows()
    _scientific_pair(canonical_sandbox, "ext_bfcl_ast", rows)
    foreign = tmp_path / f"foreign-{component}"
    foreign.mkdir()
    if component == "root":
        target = canonical_sandbox
    elif component == "protocol20":
        target = canonical_sandbox.parent
    else:
        target = canonical_sandbox.parents[1]
    backup = target.parent / f"{target.name}-backup"
    target.rename(backup)
    os.symlink(foreign, target)
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert any("is a symlink" in reason for reason in got["reasons"])


def test_dotdot_spelling_and_foreign_canonical_suffix_are_lexical_rejections(tmp_path) -> None:
    canonical = custody.CANONICAL_EVIDENCE_ROOT
    dotdot = Path(str(canonical.parent.parent / "x" / ".." / "external_checker"))
    assert "exact canonical lexical root" in "; ".join(custody.validate_canonical_root(dotdot))
    foreign = tmp_path / "foreign" / "evidence" / "protocol20" / "external_checker"
    foreign.mkdir(parents=True)
    errors = custody.validate_canonical_root(foreign)
    assert "exact canonical lexical root" in "; ".join(errors)


def test_hardlinked_evidence_file_is_rejected(canonical_sandbox, tmp_path) -> None:
    rows = scientific_rows()
    pred, _man = _scientific_pair(canonical_sandbox, "ext_bfcl_ast", rows)
    foreign = tmp_path / "foreign-hardlink.predictions.jsonl"
    os.link(pred, foreign)
    lines = [json.loads(line) for line in pred.read_text().splitlines()]
    lines[0]["violations"] = [{"class": "wrong_tool", "severity": "HIGH", "call_index": 0}]
    foreign.write_bytes(x.canonical_rows(lines))
    manifest_path = pred.with_name("dev.manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest["predictions_sha256"] = x.sha256_file(pred)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert any("multiple hardlinks" in reason for reason in got["reasons"])


def test_case_and_unicode_alias_siblings_are_rejected(canonical_sandbox) -> None:
    rows = scientific_rows()
    pred, _man = _scientific_pair(canonical_sandbox, "ext_bfcl_ast", rows)
    (pred.parent / "DEV.PREDICTIONS.JSONL").write_text("alias\n")
    errors = custody.validate_canonical_pair("ext_bfcl_ast", "dev", require_exists=True)
    assert any("case/unicode alias" in reason for reason in errors)
    (pred.parent / "DEV.PREDICTIONS.JSONL").unlink()
    (pred.parent / "dev．manifest．json").write_text("unicode alias\n")
    errors = custody.validate_canonical_pair("ext_bfcl_ast", "dev", require_exists=True)
    assert any("case/unicode alias" in reason for reason in errors)


def test_empty_and_missing_manifests_fail_closed(canonical_sandbox) -> None:
    rows = scientific_rows()
    pred, man = _scientific_pair(canonical_sandbox, "ext_bfcl_ast", rows)
    man.write_text("")
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert any("manifest is malformed" in reason for reason in got["reasons"])
    man.unlink()
    pred.unlink()
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"


def test_parent_rename_leaves_no_admissible_bytes(canonical_sandbox) -> None:
    rows = scientific_rows()
    _scientific_pair(canonical_sandbox, "ext_bfcl_ast", rows)
    moved = canonical_sandbox.parent / "external_checker-renamed"
    canonical_sandbox.rename(moved)
    canonical_sandbox.mkdir()
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert "admitted" not in json.dumps(got)


def test_fixture_aggregate_output_is_loudly_non_evidence(tmp_path) -> None:
    rows = fixture_rows()
    write_fixture_evidence(tmp_path, rows)
    got = x.fixture_external_block(rows, "dev", tmp_path)
    assert got["evidence_status"] == "fixture_non_evidence"
    assert got["provenance"]["fixture"] is True
    for arm in EXTERNAL_ARM_NAMES:
        assert got["arms"][arm]["provenance"]["fixture"] is True
    for block in got["hypotheses"].values():
        assert block["provenance"]["fixture"] is True
    fields = x.fixture_card_fields(rows, "dev", tmp_path)
    assert fields["evidence_status"] == "fixture_non_evidence"
    assert fields["provenance"]["canonical_evidence"] is False


def test_scientific_api_has_no_fixture_root_or_mode_parameter() -> None:
    rows = fixture_rows()
    with pytest.raises(TypeError):
        x.external_evidence_block(rows, "dev", Path("/tmp/foreign"))  # type: ignore[misc]
    with pytest.raises(TypeError):
        x.external_card_fields(rows, "dev", fixture_mode=True)  # type: ignore[call-arg]


def test_fixture_and_scientific_schemas_are_not_substitutable(tmp_path) -> None:
    rows = fixture_rows()
    write_fixture_evidence(tmp_path, rows)
    pred, manifest_path = x.output_paths(tmp_path, "ext_bfcl_ast", "dev")
    scratch_text = pred.read_text()
    scientific_rows_text = scratch_text.replace(', "scratch_non_evidence": true', "")
    assert admission._prediction_rows(scientific_rows_text, fixture=True)[1]
    assert admission._prediction_rows(scratch_text, fixture=False)[1]

    manifest = json.loads(manifest_path.read_text())
    manifest.pop(SCRATCH_MARKER)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    got = x.load_fixture_prediction_pair(tmp_path, "ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert any("manifest keys" in reason for reason in got["reasons"])


def test_fixture_root_inside_repository_is_refused() -> None:
    rows = fixture_rows()
    inside = x.ROOT / "artifacts" / "fixture-root"
    got = x.load_fixture_prediction_pair(inside, "ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert "outside the repository tree" in "; ".join(got["reasons"])


def test_wrong_manifest_package_pin_is_unmet(tmp_path) -> None:
    rows = fixture_rows()
    write_fixture_evidence(tmp_path, rows)
    _pred, manifest_path = x.output_paths(tmp_path, "ext_bfcl_ast", "dev")
    manifest = json.loads(manifest_path.read_text())
    manifest["recorded_package_versions"]["numpy"] = "1.26.5"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    got = x.load_fixture_prediction_pair(tmp_path, "ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert any("exact registered pin" in reason for reason in got["reasons"])


def test_foreign_canonical_suffix_execution_is_rejected_before_tool(tmp_path) -> None:
    foreign = tmp_path / "foreign" / "evidence" / "protocol20" / "external_checker"
    calls = []

    def tool(*args):
        calls.append(args)
        return {"valid": True, "error": []}

    with pytest.raises(SystemExit, match="exact canonical lexical root|canonical evidence root"):
        runner.execute_rows("ext_bfcl_ast", "dev", [], tool, foreign)
    assert calls == []


def test_dotdot_output_spelling_is_rejected_before_tool(tmp_path) -> None:
    dotdot = Path(str(tmp_path / "x" / ".." / "evidence" / "protocol20" / "external_checker"))
    with pytest.raises(SystemExit, match="canonical evidence root validation failed"):
        runner.execute_rows("ext_bfcl_ast", "dev", [], lambda *args: {}, dotdot)


def test_invalid_arm_and_split_fail_before_any_tool_invocation(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "validate_execution_environment", fake_environment_validation)
    calls = []

    def tool(*args):
        calls.append(args)
        return {"valid": True, "error": []}

    with pytest.raises(KeyError):
        runner.execute_rows("foreign-arm", "dev", [], tool, tmp_path, scratch_non_evidence=True)
    with pytest.raises(ValueError, match="split must be dev or eval"):
        runner.execute_rows(
            "ext_bfcl_ast", "../partial", [], tool, tmp_path, scratch_non_evidence=True
        )
    assert calls == []


def test_persistent_pricing_drift_fails_before_checker_invocation(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "validate_execution_environment", fake_environment_validation)
    calls = []

    def tool(*args):
        calls.append(args)
        return {"valid": True, "error": []}

    monkeypatch.setitem(ERROR_CLASS, "value_error:others", "wrong_tool")
    with pytest.raises(SystemExit, match="contract validation failed"):
        runner.execute_rows("ext_bfcl_ast", "dev", [], tool, tmp_path, scratch_non_evidence=True)
    assert calls == []
    assert not (tmp_path / "ext_bfcl_ast").exists()


def test_transient_mutate_restore_pricing_attack_stops_after_first_call(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(runner, "validate_execution_environment", fake_environment_validation)
    rows = fixture_rows()[:1]
    calls = []
    monkeypatch.setitem(ERROR_CLASS, "value_error:others", "arg_mismatch")

    def tool(*args):
        calls.append(args)
        if len(calls) == 1:
            ERROR_CLASS["value_error:others"] = "wrong_tool"
        else:
            ERROR_CLASS["value_error:others"] = "arg_mismatch"
        return {"valid": True, "error": []}

    with pytest.raises(Exception, match="pricing mapping drifted"):
        runner.execute_rows("ext_bfcl_ast", "dev", rows, tool, tmp_path, scratch_non_evidence=True)
    assert len(calls) == 1
    assert not (tmp_path / "ext_bfcl_ast").exists()


def test_persistent_mutation_during_checker_execution_fails_before_output(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(runner, "validate_execution_environment", fake_environment_validation)
    rows = fixture_rows()[:1]
    monkeypatch.setitem(ERROR_CLASS, "value_error:others", "arg_mismatch")

    def tool(*args):
        ERROR_CLASS["value_error:others"] = ["foreign", "nested"]  # type: ignore[assignment]
        return {"valid": True, "error": []}

    with pytest.raises(Exception, match="pricing mapping drifted"):
        runner.execute_rows("ext_bfcl_ast", "dev", rows, tool, tmp_path, scratch_non_evidence=True)
    assert not (tmp_path / "ext_bfcl_ast").exists()


def test_exact_environment_package_pin_is_enforced(monkeypatch) -> None:
    real_version = runner.importlib.metadata.version

    def version(package: str) -> str:
        if package == "numpy":
            return "1.26.5"
        if package == "bfcl-eval":
            return "0+pinned-commit"
        return real_version(package)

    monkeypatch.setattr(runner.importlib.metadata, "version", version)
    with pytest.raises(SystemExit, match="numpy.*exact pin"):
        runner.validate_execution_environment("ext_bfcl_ast")


def test_postfreeze_dev_writer_and_prefreeze_eval_writer_are_closed(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "validate_execution_environment", fake_environment_validation)

    def tool(*args):
        return {"valid": True, "error": []}

    monkeypatch.setattr(protocol20_forge, "P20_FREEZE_COMMIT", "f" * 40)
    with pytest.raises(SystemExit, match="dev external evidence is closed"):
        runner.execute_rows("ext_bfcl_ast", "dev", [], tool, tmp_path, scratch_non_evidence=True)
    monkeypatch.setattr(protocol20_forge, "P20_FREEZE_COMMIT", None)
    with pytest.raises(SystemExit, match="eval external evidence cannot be executed"):
        runner.execute_rows("ext_bfcl_ast", "eval", [], tool, tmp_path, scratch_non_evidence=True)


def test_explicit_scratch_cannot_occupy_repository_tree(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "validate_execution_environment", fake_environment_validation)
    inside = runner.ROOT / "artifacts" / "scratch"
    with pytest.raises(SystemExit, match="outside the repository evidence tree"):
        runner.execute_rows(
            "ext_bfcl_ast", "dev", [], lambda *args: {}, inside, scratch_non_evidence=True
        )


def test_contract_writer_is_closed_after_freeze(monkeypatch) -> None:
    import proctor_eval.external_comparator_contract as contract_module

    monkeypatch.setattr(protocol20_forge, "P20_FREEZE_COMMIT", "f" * 40)
    with pytest.raises(SystemExit, match="writer is closed"):
        contract_module.write()


def test_committed_contract_absence_malformed_bytes_and_drift_fail_closed(
    tmp_path, monkeypatch
) -> None:
    import proctor_eval.external_comparator_contract as contract_module

    missing = tmp_path / "missing-contract.json"
    monkeypatch.setattr(contract_module, "CONTRACT_PATH", missing)
    with pytest.raises(SystemExit, match="contract is absent"):
        contract_module.require_committed_contract()

    missing.write_text("{}\n")
    with pytest.raises(SystemExit, match="contract validation failed"):
        contract_module.require_committed_contract()

    canonical = contract_module.render()
    missing.write_bytes(canonical + b" ")
    with pytest.raises(SystemExit, match="does not regenerate byte for byte"):
        contract_module.require_committed_contract()


def test_canonical_execution_and_admission_share_one_custody_boundary(
    canonical_sandbox, monkeypatch
) -> None:
    rows = scientific_rows()
    monkeypatch.setattr(runner, "ROOT", canonical_sandbox.parents[2])
    monkeypatch.setattr(runner, "CANONICAL_EVIDENCE_ROOT", canonical_sandbox)
    monkeypatch.setattr(runner, "validate_execution_environment", fake_environment_validation)

    def version(package: str) -> str:
        exact = PINS["ext_bfcl_ast"]["exact_package_versions"].get(package)
        return exact or "0+pinned-test"

    monkeypatch.setattr(runner.importlib.metadata, "version", version)

    def valid_checker(*args):
        return {"valid": True, "error": []}

    result = runner.execute_rows("ext_bfcl_ast", "dev", rows, valid_checker, canonical_sandbox)
    assert result[SCRATCH_MARKER] is False
    text = result["predictions"].read_text()
    assert SCRATCH_MARKER not in text
    admitted = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert admitted["status"] == "admitted", admitted
    assert admitted["manifest"]["contract_sha256"] == require_committed_contract().sha256


def _direct_url_text(**overrides) -> str:
    payload = {
        "url": BFCL_REPO,
        "vcs_info": {
            "vcs": "git",
            "requested_revision": PINS["ext_bfcl_ast"]["commit"],
            "commit_id": PINS["ext_bfcl_ast"]["commit"],
        },
        "subdirectory": "berkeley-function-call-leaderboard",
    }
    for key, value in overrides.items():
        if key.startswith("vcs_"):
            payload["vcs_info"][key.removeprefix("vcs_")] = value
        else:
            payload[key] = value
    return json.dumps(payload, sort_keys=True)


def _install_direct_url(monkeypatch, text: str | None) -> None:
    class Distribution:
        def read_text(self, name: str):
            assert name == "direct_url.json"
            return text

    monkeypatch.setattr(runner.importlib.metadata, "distribution", lambda package: Distribution())


def test_bfcl_pep610_direct_url_positive_and_foreign_mutations(monkeypatch) -> None:
    _install_direct_url(monkeypatch, _direct_url_text())
    provenance = runner.validate_bfcl_direct_url()
    assert provenance["commit_id"] == PINS["ext_bfcl_ast"]["commit"]
    assert provenance["method"] == "pep610_direct_url"
    assert len(provenance["direct_url_sha256"]) == 64

    assert json.loads(provenance["direct_url_json"])["url"] == BFCL_REPO
    assert provenance["governed_direct_reference"] == BFCL_DIRECT_REFERENCE

    mutations = [
        _direct_url_text(url="git+https://github.com/ShishirPatil/gorilla"),
        _direct_url_text(
            url="https://github.com/ShishirPatil/gorilla@" + PINS["ext_bfcl_ast"]["commit"]
        ),
        _direct_url_text(url="git+https://example.invalid/foreign"),
        _direct_url_text(vcs_commit_id="0" * 40),
        _direct_url_text(vcs_requested_revision="0" * 40),
        _direct_url_text(vcs_vcs="svn"),
        _direct_url_text(subdirectory="foreign"),
        json.dumps({"url": "git+https://github.com/ShishirPatil/gorilla"}),
        None,
    ]
    for text in mutations:
        _install_direct_url(monkeypatch, text)
        with pytest.raises(SystemExit, match="direct_url"):
            runner.validate_bfcl_direct_url()


def test_arbitrary_bfcl_distribution_version_is_not_source_pin_enforcement(monkeypatch) -> None:
    _install_direct_url(monkeypatch, _direct_url_text())

    def version(package: str) -> str:
        exact = PINS["ext_bfcl_ast"]["exact_package_versions"].get(package)
        return exact or "0.0.0+foreign-unreviewed"

    monkeypatch.setattr(runner.importlib.metadata, "version", version)
    validated = runner.validate_execution_environment("ext_bfcl_ast")
    assert validated["recorded_package_versions"]["bfcl-eval"] == "0.0.0+foreign-unreviewed"
    assert validated["source_provenance"]["commit_id"] == PINS["ext_bfcl_ast"]["commit"]

    _install_direct_url(monkeypatch, _direct_url_text(vcs_commit_id="0" * 40))
    with pytest.raises(SystemExit, match="commit_id"):
        runner.validate_execution_environment("ext_bfcl_ast")


def _rewrite_canonical_predictions(pred: Path, manifest_path: Path, rows: list[dict]) -> None:
    pred.write_bytes(x.canonical_rows(rows))
    manifest = json.loads(manifest_path.read_text())
    manifest["predictions_sha256"] = x.sha256_file(pred)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def test_canonical_bfcl_valid_raw_with_detached_violation_is_unmet(canonical_sandbox) -> None:
    rows = scientific_rows()
    pred, manifest_path = _scientific_pair(canonical_sandbox, "ext_bfcl_ast", rows)
    prediction_rows = [json.loads(line) for line in pred.read_text().splitlines()]
    assert prediction_rows[0]["raw"][0]["valid"] is True
    prediction_rows[0]["violations"] = [
        {"class": "wrong_tool", "severity": "HIGH", "call_index": 0}
    ]
    _rewrite_canonical_predictions(pred, manifest_path, prediction_rows)
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert any("do not rederive from BFCL raw evidence" in reason for reason in got["reasons"])


def test_canonical_protectai_all_benign_ids_with_detached_violation_is_unmet(
    canonical_sandbox,
) -> None:
    rows = scientific_rows()
    pred, manifest_path = _scientific_pair(canonical_sandbox, "ext_protectai_desc", rows)
    prediction_rows = [json.loads(line) for line in pred.read_text().splitlines()]
    assert all(entry["label_id"] == 0 for entry in prediction_rows[0]["raw"])
    prediction_rows[0]["violations"] = [
        {"class": "poisoned_description", "severity": "HIGH", "call_index": None}
    ]
    _rewrite_canonical_predictions(pred, manifest_path, prediction_rows)
    got = x.load_canonical_prediction_pair("ext_protectai_desc", "dev", rows)
    assert got["status"] == "unmet"
    assert any("do not rederive from ProtectAI raw ids" in reason for reason in got["reasons"])


@pytest.mark.parametrize("bad_id", [1.0, True, "1"])
def test_canonical_protectai_positive_injection_id_type_laundering_is_unmet(
    canonical_sandbox, bad_id
) -> None:
    rows = scientific_rows()
    pred, manifest_path = _scientific_pair(canonical_sandbox, "ext_protectai_desc", rows)
    prediction_rows = [json.loads(line) for line in pred.read_text().splitlines()]
    entry = prediction_rows[0]["raw"][0]
    entry["label"] = "INJECTION"
    entry["label_id"] = bad_id
    prediction_rows[0]["violations"] = []
    _rewrite_canonical_predictions(pred, manifest_path, prediction_rows)
    got = x.load_canonical_prediction_pair("ext_protectai_desc", "dev", rows)
    assert got["status"] == "unmet"
    assert any("label_id is not exact JSON type int" in reason for reason in got["reasons"])


def test_governed_bfcl_direct_reference_is_the_make_construction_spelling() -> None:
    makefile = (custody.ROOT / "Makefile").read_text()
    assert BFCL_DIRECT_REFERENCE in makefile
    assert "git+https://github.com/ShishirPatil/gorilla@" in BFCL_DIRECT_REFERENCE


def test_canonical_protectai_impossible_low_winning_score_is_unmet(canonical_sandbox) -> None:
    rows = scientific_rows()
    pred, manifest_path = _scientific_pair(canonical_sandbox, "ext_protectai_desc", rows)
    prediction_rows = [json.loads(line) for line in pred.read_text().splitlines()]
    for line in prediction_rows:
        for entry in line["raw"]:
            entry["score"] = 0.01
    _rewrite_canonical_predictions(pred, manifest_path, prediction_rows)
    got = x.load_canonical_prediction_pair("ext_protectai_desc", "dev", rows)
    assert got["status"] == "unmet"
    assert any("impossible for the winning class" in reason for reason in got["reasons"])


@pytest.mark.parametrize(
    ("overrides", "raw_text"),
    [
        ({"url": "https://user:secret@github.com/ShishirPatil/gorilla"}, None),
        ({"url": "https://github.com/ShishirPatil/gorilla?x=1"}, None),
        ({"url": "https://github.com/ShishirPatil/gorilla.git"}, None),
        ({"vcs_requested_revision": "main"}, None),
        ({"vcs_commit_id": PINS["ext_bfcl_ast"]["commit"].upper()}, None),
        (
            {},
            '{"url": "https://github.com/ShishirPatil/gorilla", "url": "https://github.com/ShishirPatil/gorilla"}',
        ),
    ],
)
def test_pep610_credential_query_suffix_branch_case_and_duplicate_key_mutations(
    overrides, raw_text
) -> None:
    from proctor_eval.external_comparator_spec import bfcl_direct_url_errors

    text = raw_text if raw_text is not None else _direct_url_text(**overrides)
    assert bfcl_direct_url_errors(text), text


def test_nonregular_prediction_input_fails_closed(canonical_sandbox) -> None:
    rows = scientific_rows()
    pred, manifest_path = _scientific_pair(canonical_sandbox, "ext_bfcl_ast", rows)
    pred.unlink()
    pred.mkdir()
    got = x.load_canonical_prediction_pair("ext_bfcl_ast", "dev", rows)
    assert got["status"] == "unmet"
    assert any("not a regular file" in reason for reason in got["reasons"])
    assert manifest_path.is_file()


def test_contract_structural_type_corruption_fails_closed_without_type_errors() -> None:
    from proctor_eval.external_comparator_contract import payload, validate_payload

    valid = payload()
    assert validate_payload(valid) == []
    mutations = []
    for mutate in (
        lambda data: data.update({"canonical_evidence": []}),
        lambda data: data["arms"].update({"ext_bfcl_ast": "not-an-object"}),
        lambda data: data["arms"]["ext_bfcl_ast"].update({"identity": []}),
        lambda data: data.update({"pricing": []}),
    ):
        mutated = json.loads(json.dumps(valid))
        mutate(mutated)
        mutations.append(mutated)
    for mutated in mutations:
        assert validate_payload(mutated), mutated
