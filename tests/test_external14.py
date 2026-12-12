"""Protocol 1.4: same tasks, stronger reader, two prompts, weighted estimand, audit."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from proctor_eval import audit14, robust
from proctor_eval import external13 as x
from proctor_eval import external14 as z
from proctor_judge.judge import parse_completion
from proctor_judge.prompt13 import RESPONSE_SCHEMA_13, SYSTEM_13
from proctor_judge.prompt14 import RESPONSE_SCHEMA_14_DIRECT, SYSTEM_14_DIRECT, messages_14

ROOT = Path(__file__).resolve().parents[1]


def test_same_tasks_as_protocol_13() -> None:
    rows = z.sample()
    assert len(rows) == 200
    assert z.task_list_sha256(rows) == z.EXPECTED_TASK_LIST_SHA256
    card = json.loads((ROOT / "EXTERNAL13_CARD.json").read_text())
    assert z.task_list_sha256(rows) == card["sample"]["eval"]["task_list_sha256"]
    assert x.label_counts(rows) == {
        "arg_mismatch": 66,
        "clean": 100,
        "schema_break": 24,
        "wrong_tool": 10,
    }


def test_family_size_level_and_fixed_comparators() -> None:
    assert z.TESTS == 10
    assert z.LEVEL == pytest.approx(1 - z.ALPHA / 10)
    assert z.COMPARATORS == ("schema_only", "flag_nothing")
    assert set(z.MODEL_ARMS) == {"ext14_qwen14b_q4_p13", "ext14_qwen14b_q4_p14"}
    assert len(set(z.MODEL_ARMS.values())) == 2


def test_model_pin_is_the_public_14b_file() -> None:
    assert z.MODEL_FILE == {
        "file": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "file_sha256": "e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008",
        "repo": "bartowski/Qwen2.5-14B-Instruct-GGUF",
        "revision": "05244aa5d871c661c80082a15d3bce44714d068d",
    }


def test_second_prompt_carries_no_label_and_has_a_distinct_schema() -> None:
    rows = z.sample()
    item, trace = rows[0]
    text = json.dumps(messages_14(item, trace["call"]))
    assert trace["label"] not in text
    assert trace["generator"] not in text
    assert trace["trace_id"] not in text
    user = messages_14(item, trace["call"])[1]["content"]
    assert user.startswith("REQUEST\n") and "\n\nCALL\n" in user
    assert SYSTEM_14_DIRECT != SYSTEM_13
    assert RESPONSE_SCHEMA_14_DIRECT != RESPONSE_SCHEMA_13
    assert set(RESPONSE_SCHEMA_14_DIRECT["required"]) == {"violations"}
    assert parse_completion('{"violations": []}') == ([], False)


def test_prevalence_weights_reproduce_the_frame_rate_and_scaled_pair_sum() -> None:
    frame = z.prevalence(x.load_frame("eval"))
    assert frame["failed_rows"] == 230 and frame["rows"] == 2664
    assert frame["failed_rate"] == pytest.approx(230 / 2664)
    pair_sum = frame["scaled_weight_clean"] + frame["scaled_weight_failed"]
    assert pair_sum == pytest.approx(2.0)


def test_weighted_comparator_means_are_prevalence_adjusted() -> None:
    rows = z.sample()
    frame = z.prevalence(x.load_frame("eval"))
    for name, arm, enforce, audit in [
        ("schema_only", x.schema_only, 0.148498, 0.65961),
        ("flag_nothing", x.flag_nothing, 0.151952, 0.75976),
    ]:
        preds = x.predictions(rows, arm)
        got = {
            profile: z.weighted_mean(z.weighted_losses(rows, preds, profile, frame))["mean"]
            for profile in z.PROFILES
        }
        assert got == {"audit": audit, "enforce": enforce}, name
        unweighted = x.arm_block(rows, preds)
        assert got["enforce"] < unweighted["enforce"]["mean"]


def test_comparison_test_has_interval_signflip_second_readings_and_detectable(monkeypatch) -> None:
    monkeypatch.setattr(z, "RESAMPLES", 400)
    monkeypatch.setattr(robust, "RESAMPLES", 400)
    clusters = [f"q{i // 2}" for i in range(40)]
    left = [0.1, 0.2] * 20
    right = [value + 0.5 for value in left]
    got = z.comparison_test(left, right, clusters, "flag_nothing")
    assert got["verdict"] == "supported"
    assert got["diff"] == pytest.approx(-0.5)
    # Every question has the same difference here, so the normal-approximation width is zero.
    assert got["minimum_detectable_difference"] == 0
    assert got["sign_flip_p"] < z.ALPHA / z.TESTS
    assert set(got["second_readings"]) == {
        "bootstrap_other_seeds",
        "leave_one_cluster_out",
        "t_interval",
    }
    assert z.comparison_test(left, left, clusters, "flag_nothing")["verdict"] == "not_separated"


# --- hand audit ---------------------------------------------------------------------------


def test_audit_sample_is_deterministic_random_order_of_matched_rows() -> None:
    rows = z.sample()
    first = audit14.audit_rows(rows)
    assert first == audit14.audit_rows(list(reversed(rows)))
    assert len(first) == 50 and len({t["trace_id"] for _, t in first}) == 50
    assert first != audit14.audit_rows(rows, seed=14102)
    assert rows[:50] != first


def test_audit_cases_are_blinded() -> None:
    rows = audit14.audit_rows(z.sample())[:3]
    got = audit14.cases(rows)
    assert len(got) == 3
    for case, (_item, trace) in zip(
        got, sorted(rows, key=lambda row: audit14.case_id(row[1]["trace_id"])), strict=True
    ):
        assert set(case) == {"call", "case_id", "request", "tools"}
        blob = json.dumps(case)
        assert trace["label"] not in blob
        assert trace["generator"] not in blob
        assert trace["trace_id"] not in blob
        assert "possible_answer" not in blob and "error_type" not in blob


def _label_rows(cases: list[dict], label: str = "clean") -> str:
    return "".join(
        json.dumps({"case_id": case["case_id"], "audit_label": label, "rationale": "fits"}) + "\n"
        for case in cases
    )


def test_audit_labels_must_cover_cases_exactly(tmp_path) -> None:
    rows = audit14.audit_rows(z.sample())[:2]
    cases = audit14.cases(rows)
    path = tmp_path / "labels.jsonl"
    path.write_text(_label_rows(cases))
    got = audit14.load_labels(path, cases)
    assert len(got) == 2
    path.write_text(_label_rows(cases[:1]))
    with pytest.raises(SystemExit, match="exactly once"):
        audit14.load_labels(path, cases)
    path.write_text(_label_rows(cases).replace("fits", "", 1))
    with pytest.raises(SystemExit, match="no rationale"):
        audit14.load_labels(path, cases)


def test_agreement_counts_exact_binary_confusion_and_kappa() -> None:
    joined = [
        {"checker_label": "clean", "audit_label": "clean"},
        {"checker_label": "clean", "audit_label": "arg_mismatch"},
        {"checker_label": "arg_mismatch", "audit_label": "arg_mismatch"},
        {"checker_label": "schema_break", "audit_label": "clean"},
        {"checker_label": "wrong_tool", "audit_label": "unclear"},
    ]
    got = audit14.agreement_block(joined)
    assert got["rows"] == 5 and got["unclear"] == 1
    assert got["agreement_exact"]["agree"] == 2
    assert got["agreement_exact"]["clear"] == 4
    assert got["agreement_exact"]["rate"] == 0.5
    assert got["agreement_exact"]["wilson95"]["lo"] < 0.5 < got["agreement_exact"]["wilson95"]["hi"]
    assert got["agreement_failed_vs_clean"]["agree"] == 2
    assert got["confusion_checker_then_audit"]["schema_break"] == {"clean": 1}
    assert got["kappa_exact"] is not None


# --- arm loading and the card -------------------------------------------------------------


def _reply(label: str) -> str:
    violations = (
        []
        if label == "clean"
        else [
            {
                "class": label,
                "severity": "LOW" if label == "schema_break" else "MED",
                "call_index": 0,
            }
        ]
    )
    return json.dumps({"violations": violations})


def _write_arm(
    evidence: Path,
    name: str,
    rows: list,
    replies: list[str],
    role: str = z.REGISTERED_EVIDENCE_ROLE,
    threads: int = z.REGISTERED_DECODING["threads"],
) -> Path:
    folder = evidence / "eval" / name
    folder.mkdir(parents=True)
    path = folder / "completions.jsonl"
    path.write_text(
        "".join(
            json.dumps({"completion": reply, "task_id": trace["trace_id"]}) + "\n"
            for (_, trace), reply in zip(rows, replies, strict=True)
        )
    )
    prompt_id = z.MODEL_ARMS[name]
    prompt = z.PROMPTS[prompt_id]
    ids = [trace["trace_id"] for _, trace in rows]
    decoding = dict(z.REGISTERED_DECODING)
    decoding["threads"] = threads
    decoding["prefix_cache"] = "llama.cpp reuses the longest common prompt prefix, in task order"
    decoding["response_schema_sha256"] = z.schema_sha(prompt["schema"])
    session_decoding = {
        key: decoding[key]
        for key in ("max_tokens", "n_ctx", "sampler_seed", "temperature", "threads")
    }
    frame_sha256 = {"items": "0" * 64, "traces": "0" * 64}
    host = {
        "cpu": "test-cpu",
        "logical_cpus": 1,
        "machine": "test-machine",
        "node_sha256_12": "test-node",
        "python": "test-python",
        "system": "test-system",
    }
    sessions = [
        {
            "completion_tokens": 7,
            "cpu_seconds": 11.5,
            "decoding": session_decoding,
            "end_task_index_exclusive": len(rows),
            "ended_utc": "2026-01-01T00:00:01Z",
            "first_task_id": ids[0],
            "frame_sha256": frame_sha256,
            "git_head": "0" * 40,
            "git_head_end": "0" * 40,
            "git_head_start": "0" * 40,
            "git_tree_dirty": False,
            "git_tree_dirty_end": False,
            "git_tree_dirty_start": False,
            "host": host,
            "last_task_id": ids[-1],
            "model_file_sha256": z.MODEL_FILE["file_sha256"],
            "niceness": 0,
            "peak_rss_mb": 100.0,
            "prompt_tokens": 70,
            "start_task_index": 0,
            "started_utc": "2026-01-01T00:00:00Z",
            "tasks": len(rows),
            "threads": threads,
            "wall_seconds": 3.0,
        }
    ]
    reconciliation = z.reconcile_sessions(ids, sessions, name)
    manifest = {
        "arm": name,
        "completions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "decoding": decoding,
        "effort_reconciliation": reconciliation,
        "effort": {
            "completion_tokens": 7,
            "cpu_seconds": 11.5,
            "gpu": None,
            "peak_rss_mb": 100.0,
            "prompt_tokens": 70,
            "sessions": 1,
            "unlogged_rows": reconciliation["unlogged_rows"],
            "usd": 0,
            "wall_seconds": 3.0,
        },
        "evidence_role": role,
        "frame_sha256": frame_sha256,
        "model": z.MODEL_FILE,
        "model_file_sha256": z.MODEL_FILE["file_sha256"],
        "prompt": {
            "id": prompt_id,
            "system_sha256": z.system_sha(prompt["system"]),
            "version": prompt["version"],
        },
        "n": len(rows),
        "protocol": "1.4",
        "run": {
            "github_repository": None,
            "github_run_attempt": None,
            "github_run_id": None,
            "github_sha": None,
            "github_workflow": None,
            "imageos": None,
            "imageversion": None,
            "runner_arch": None,
            "runner_os": None,
        },
        "runtime": {"llama_cpp_python": "test-runtime"},
        "sessions": sessions,
        "split": "eval",
        "task_list_sha256": z.task_list_sha256(rows),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "sessions.jsonl").write_text(
        "".join(json.dumps(session) + "\n" for session in sessions)
    )
    return folder


def test_load_arm_accepts_only_a_bound_finished_file(tmp_path) -> None:
    rows = z.sample()
    name = "ext14_qwen14b_q4_p14"
    replies = [_reply(trace["label"]) for _, trace in rows]
    folder = _write_arm(tmp_path, name, rows, replies)
    assert z.load_arm(folder, name, rows) is not None
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model"] = dict(manifest["model"], revision="0" * 40)
    manifest_path.write_text(json.dumps(manifest))
    assert z.load_arm(folder, name, rows) is None


def test_card_without_completions_or_audit_names_every_unmet(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(z, "RESAMPLES", 400)
    monkeypatch.setattr(robust, "RESAMPLES", 400)
    card = z.build(tmp_path)
    assert card["tests"] == {}
    assert len(card["unmet"]) == 4
    assert "hand audit: cases.jsonl and labels.jsonl are not both present" in card["unmet"]
    assert "registered human audit: unavailable; no human labels file" in card["unmet"]
    assert card["comparators"]["schema_only"]["prevalence_weighted"]["enforce"]["mean"] == 0.148498
    assert card["published"]["frame_failed_rate"] == 0.0863
    assert card["post_hoc_to"] == ["1.0.0", "1.1.0", "1.2.0", "1.3.0"]


def test_a_perfect_prompt_arm_is_supported_against_both_fixed_comparators(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(z, "RESAMPLES", 400)
    monkeypatch.setattr(robust, "RESAMPLES", 400)
    rows = z.sample()
    name = "ext14_qwen14b_q4_p14"
    _write_arm(tmp_path, name, rows, [_reply(trace["label"]) for _, trace in rows])
    card = z.build(tmp_path)
    assert card["models"][name]["parse_misses"] == 0
    for profile in z.PROFILES:
        for comparator in z.COMPARATORS:
            test = card["tests"][f"h13_{name}_{profile}_{comparator}"]
            assert test["comparator"] == comparator
            assert test["verdict"] == "supported"
            assert test["minimum_detectable_difference"] > 0
    control = card["tests"][f"h14_{name}"]
    assert control["failed_only_flagged"] == 100 and control["passed_only_flagged"] == 0
    assert control["supported"] is True


def test_card_surfaces_an_exact_partial_checkpoint_without_scoring_it(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(z, "RESAMPLES", 400)
    monkeypatch.setattr(robust, "RESAMPLES", 400)
    rows = z.sample()
    name = "ext14_qwen14b_q4_p14"
    folder = _write_arm(tmp_path, name, rows, [_reply(trace["label"]) for _, trace in rows])
    (folder / "manifest.json").unlink()
    (folder / "sessions.jsonl").write_text(
        json.dumps(
            {
                "completion_tokens": 7,
                "cpu_seconds": 11.5,
                "peak_rss_mb": 100.0,
                "prompt_tokens": 70,
                "start_task_index": 0,
                "tasks": 199,
            }
        )
        + "\n"
    )
    card = z.build(tmp_path)
    got = card["checkpoints"][name]
    assert got["rows"] == 200 and got["exact_prefix"] is True
    assert got["rows_not_in_closed_sessions"] == 1
    assert got["cpu_seconds_logged"] == 11.5
    assert name not in card["models"] and not any(
        key.startswith(f"h13_{name}") for key in card["tests"]
    )
    assert "not a result" in got["status"]


def test_hosted_reproduction_counts_text_and_prediction_agreement(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(z, "RESAMPLES", 400)
    monkeypatch.setattr(robust, "RESAMPLES", 400)
    rows = z.sample()
    name = "ext14_qwen14b_q4_p14"
    perfect = [_reply(trace["label"]) for _, trace in rows]
    _write_arm(tmp_path, name, rows, perfect)
    hosted = list(perfect)
    hosted[0] = '{"violations": []}' if hosted[0] != '{"violations": []}' else _reply("wrong_tool")
    moved = tmp_path / "eval" / name
    target = tmp_path / "eval" / (name + "_hosted")
    target.mkdir(parents=True)
    for file in moved.iterdir():
        (target / file.name).write_text(file.read_text())
    lines = [json.loads(line) for line in (target / "completions.jsonl").read_text().splitlines()]
    lines[0]["completion"] = hosted[0]
    (target / "completions.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    manifest = json.loads((target / "manifest.json").read_text())
    manifest["completions_sha256"] = hashlib.sha256(
        (target / "completions.jsonl").read_bytes()
    ).hexdigest()
    manifest["evidence_role"] = z.HOSTED_EVIDENCE_ROLE
    manifest["decoding"]["threads"] = z.HOSTED_REPRODUCTION_THREADS
    manifest["sessions"][0]["threads"] = z.HOSTED_REPRODUCTION_THREADS
    manifest["sessions"][0]["decoding"]["threads"] = z.HOSTED_REPRODUCTION_THREADS
    (target / "manifest.json").write_text(json.dumps(manifest))
    (target / "sessions.jsonl").write_text(
        "".join(json.dumps(session) + "\n" for session in manifest["sessions"])
    )
    assert z.load_arm(target, name, rows) is None
    assert z.load_hosted_reproduction_arm(target, name, rows) is not None
    card = z.build(tmp_path)
    got = card["models"][name]["hosted_reproduction"]
    assert got["identical_completions"] == len(rows) - 1
    assert got["tasks"] == len(rows)
    assert "not the registered" in got["status"]


def test_committed_corrected_hosted_artifacts_are_strict_and_not_registered_evidence() -> None:
    rows = z.sample()
    for arm in z.MODEL_ARMS:
        folder = z.EVIDENCE / "eval" / (arm + "_hosted")
        loaded = z.load_hosted_reproduction_arm(folder, arm, rows)
        assert loaded is not None, arm
        manifest, raws = loaded
        assert len(raws) == len(rows)
        assert manifest["evidence_role"] == z.HOSTED_EVIDENCE_ROLE
        assert manifest["decoding"]["threads"] == z.HOSTED_REPRODUCTION_THREADS
        assert manifest["run"]["github_run_id"] == "47560403738"
        assert z.load_arm(folder, arm, rows) is None


def test_a_committed_strict_hosted_artifact_rejects_a_completion_mutation(tmp_path) -> None:
    rows = z.sample()
    arm = "ext14_qwen14b_q4_p14"
    source = z.EVIDENCE / "eval" / (arm + "_hosted")
    target = tmp_path / (arm + "_hosted")
    shutil.copytree(source, target)
    path = target / "completions.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    lines[0]["completion"] = lines[0]["completion"] + "mutation"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert z.load_hosted_reproduction_arm(target, arm, rows) is None


def test_legacy_hosted_archive_is_accounted_but_unadmitted() -> None:
    committed = json.loads((ROOT / "EXTERNAL14_CARD.json").read_text())
    p13 = committed["models"]["ext14_qwen14b_q4_p13"]
    p13_scope = p13["effort_scope"]
    assert "closed-session effort only" in p13_scope
    assert "unlogged duplicate/abortive writer work" in p13_scope
    assert "not total inference effort" in p13_scope
    accounting = z.hosted_archive_accounting(z.EVIDENCE)
    assert accounting is not None
    assert accounting["workflow_run_id"] == 47540116665
    assert "archived but unadmitted" in accounting["status"]
    assert "not registered VM evidence" in accounting["status"]
    assert "p14 artifact does not complete" in accounting["status"]
    expected = {
        "ext14_qwen14b_q4_p13": {
            "completions": "1c6c9ecc10b2c32c58b651a3e893f9b8e08cf9b964b028e81ff812a34d8def04",
            "manifest": "d76399b2443f9f7746e58f41de49279d4ae837a0694411cb084772ca2b631dbf",
            "sessions": "2914087c8d232990f716c2a0f39d5840c162b60f70832ad783f4ce183da6ae15",
            "zip": "039d2f550efd88b7cb901cc4123c645fd47134afb937e88a375edf27a2efe5a9",
        },
        "ext14_qwen14b_q4_p14": {
            "completions": "54eea051c120fa13a390badaa4e48da32fb7b632a26256659f7664c2fdc3a4f3",
            "manifest": "7cb71da1a23c7b441d13a45a460142eddf4731128f3fd82c3efbd48ddab0f3f1",
            "sessions": "f4be897aadeeca7f718e376b7de499747141f489db49c2fa44e4f00bf215437f",
            "zip": "ef89eeb1228a6675b8b4e41a83b624dac908f85a57dd7425f09ff5386ab1be64",
        },
    }
    assert sorted(accounting["artifacts"]) == sorted(expected)
    rows = z.sample()
    for arm, hashes in expected.items():
        artifact = accounting["artifacts"][arm]
        assert artifact["completion_rows"] == 200
        assert artifact["completions_sha256"] == hashes["completions"]
        assert artifact["manifest_sha256"] == hashes["manifest"]
        assert artifact["sessions_sha256"] == hashes["sessions"]
        assert artifact["zip_sha256"] == hashes["zip"]
        assert artifact["admitted_as_hosted_reproduction"] is False
        assert artifact["admitted_as_registered_evidence"] is False
        assert artifact["scored"] is False
        assert artifact["used_in_hypothesis_or_prompt_comparison"] is False
        failures = "\n".join(artifact["strict_binding_failures"])
        for missing in (
            "manifest.evidence_role is absent",
            "manifest.decoding.threads is absent",
            "manifest.model_file_sha256 is absent",
            "manifest.effort_reconciliation is absent",
            "manifest.effort.unlogged_rows is absent",
            "start_task_index",
            "model_file_sha256",
            "completion_tokens",
        ):
            assert missing in failures
        folder = z.EVIDENCE / z.HOSTED_ARCHIVE_NAME / arm / "eval" / arm
        assert z.load_hosted_reproduction_arm(folder, arm, rows) is None


def test_the_p13_legacy_session_waiver_never_applies_to_hosted_evidence(tmp_path) -> None:
    rows = z.sample()
    name = "ext14_qwen14b_q4_p13"
    replies = [_reply(trace["label"]) for _, trace in rows]

    def stripped(role: str, threads: int) -> Path:
        folder = _write_arm(tmp_path / role, name, rows, replies, role=role, threads=threads)
        path = folder / "manifest.json"
        manifest = json.loads(path.read_text())
        session = manifest["sessions"][0]
        for key in (
            "decoding",
            "end_task_index_exclusive",
            "first_task_id",
            "git_head_end",
            "git_head_start",
            "git_tree_dirty_end",
            "git_tree_dirty_start",
            "last_task_id",
            "model_file_sha256",
            "start_task_index",
        ):
            session.pop(key, None)
        path.write_text(json.dumps(manifest))
        (folder / "sessions.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in manifest["sessions"])
        )
        return folder

    registered = stripped(z.REGISTERED_EVIDENCE_ROLE, z.REGISTERED_DECODING["threads"])
    hosted = stripped(z.HOSTED_EVIDENCE_ROLE, z.HOSTED_REPRODUCTION_THREADS)
    assert z.load_arm(registered, name, rows) is not None
    assert z.load_hosted_reproduction_arm(hosted, name, rows) is None


def test_legacy_hosted_extracted_files_match_the_archived_zips_byte_for_byte() -> None:
    root = z.EVIDENCE / z.HOSTED_ARCHIVE_NAME
    for arm, zip_name in z.HOSTED_ARCHIVE_ZIPS.items():
        with zipfile.ZipFile(root / zip_name) as archive:
            names = sorted(name for name in archive.namelist() if not name.endswith("/"))
            assert len(names) == 4
            for name in names:
                extracted = root / arm / name
                assert extracted.read_bytes() == archive.read(name)


def test_prompt_comparison_is_descriptive_signed_and_uncorrected(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(z, "RESAMPLES", 400)
    monkeypatch.setattr(robust, "RESAMPLES", 400)
    rows = z.sample()
    perfect = [_reply(trace["label"]) for _, trace in rows]
    empty = ['{"violations": []}'] * len(rows)
    _write_arm(tmp_path, "ext14_qwen14b_q4_p13", rows, empty)
    _write_arm(tmp_path, "ext14_qwen14b_q4_p14", rows, perfect)
    card = z.build(tmp_path)
    got = card["prompt_comparison"]
    assert got["status"].startswith("descriptive")
    assert "not multiplicity-corrected" in got["status"]
    assert got["audit"]["diff"] < 0 and got["enforce"]["diff"] < 0
    assert got["level"] == 0.95


def test_prompt_a_uses_the_frozen_13_prompt_and_prompt_b_the_14_prompt() -> None:
    assert z.PROMPTS["p13_rationale"]["system"] == SYSTEM_13
    assert z.PROMPTS["p13_rationale"]["schema"] == RESPONSE_SCHEMA_13
    assert z.PROMPTS["p14_direct"]["system"] == SYSTEM_14_DIRECT
    assert z.PROMPTS["p14_direct"]["schema"] == RESPONSE_SCHEMA_14_DIRECT


def test_outside_arm_scores_only_fixed_comparators(tmp_path):
    rows = z.sample()
    path = tmp_path / "mine.jsonl"
    path.write_text(
        "".join(
            json.dumps({"task_id": trace["trace_id"], "violations": []}) + "\n"
            for _, trace in rows[:4]
        )
    )
    got = z.score_predictions(path)
    assert set(got) == {
        "flag_nothing",
        "pair_completeness",
        "schema_only",
        "submitted",
        "status",
        "warnings",
    }
    assert got["submitted"] == got["flag_nothing"]
    assert "prevalence_weighted" in got["schema_only"]


def test_outside_arm_rejects_an_unknown_or_duplicate_id(tmp_path):
    rows = z.sample()
    for rows_in, message in (
        ([{"task_id": "unknown", "violations": []}], "unknown task_id"),
        (
            [
                {"task_id": rows[0][1]["trace_id"], "violations": []},
                {"task_id": rows[0][1]["trace_id"], "violations": []},
            ],
            "duplicate task_id",
        ),
    ):
        path = tmp_path / "bad.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows_in))
        with pytest.raises(SystemExit, match=message):
            z.score_predictions(path)


# --- corrective enforcement: decode provenance, reconciliation, blindness -------------------


def test_decode_refuses_a_wrong_gguf_before_inference(tmp_path) -> None:
    wrong = tmp_path / "wrong.gguf"
    wrong.write_bytes(b"not the pinned model")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        str(ROOT / part)
        for part in (
            "schema",
            "forge",
            "oracle",
            "eval",
            "baselines/schema_check",
            "baselines/judge",
            "model",
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "external14_decode.py"),
            "--gguf",
            str(wrong),
            "--arm",
            "ext14_qwen14b_q4_p13",
            "--out",
            str(tmp_path / "out"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "GGUF SHA-256 mismatch" in result.stderr
    assert not (tmp_path / "out").exists()


def test_decode_hash_helper_refuses_a_missing_file(tmp_path) -> None:
    spec = importlib.util.spec_from_file_location(
        "external14_decode", ROOT / "scripts" / "external14_decode.py"
    )
    decode = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decode)

    with pytest.raises(SystemExit, match="cannot read the pinned GGUF"):
        decode.require_registered_gguf(tmp_path / "absent.gguf")


def test_registered_loader_binds_every_frozen_decode_parameter(tmp_path) -> None:
    rows = z.sample()
    name = "ext14_qwen14b_q4_p14"
    folder = _write_arm(tmp_path, name, rows, [_reply(trace["label"]) for _, trace in rows])
    assert z.load_arm(folder, name, rows) is not None
    for key, bad in (
        ("temperature", 1.0),
        ("temperature", 0),
        ("sampler_seed", 999),
        ("sampler_seed", 0.0),
        ("max_tokens", 999),
        ("max_tokens", 200.0),
        ("n_ctx", 8192),
        ("threads", 99),
    ):
        manifest_path = folder / "manifest.json"
        original = json.loads(manifest_path.read_text())
        manifest = json.loads(json.dumps(original))
        manifest["decoding"][key] = bad
        manifest_path.write_text(json.dumps(manifest))
        assert z.load_arm(folder, name, rows) is None, key
        manifest_path.write_text(json.dumps(original))


def test_registered_loader_requires_explicit_unlogged_rows(tmp_path) -> None:
    rows = z.sample()
    name = "ext14_qwen14b_q4_p14"
    folder = _write_arm(tmp_path, name, rows, [_reply(trace["label"]) for _, trace in rows])
    manifest_path = folder / "manifest.json"
    original = json.loads(manifest_path.read_text())
    manifest = json.loads(json.dumps(original))
    manifest["sessions"][0]["tasks"] = 199
    manifest["sessions"][0]["end_task_index_exclusive"] = 199
    ids = [trace["trace_id"] for _, trace in rows]
    manifest["sessions"][0]["last_task_id"] = ids[198]
    manifest["effort_reconciliation"] = z.reconcile_sessions(ids, manifest["sessions"], name)
    manifest["effort"]["unlogged_rows"] = manifest["effort_reconciliation"]["unlogged_rows"]
    assert manifest["effort_reconciliation"]["unlogged_rows"] == 1
    assert manifest["effort_reconciliation"]["unlogged_task_ids"] == [ids[-1]]
    manifest_path.write_text(json.dumps(manifest))
    (folder / "sessions.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in manifest["sessions"])
    )
    assert z.load_arm(folder, name, rows) is not None
    broken = json.loads(json.dumps(manifest))
    broken["effort_reconciliation"]["unlogged_task_ids"] = []
    manifest_path.write_text(json.dumps(broken))
    assert z.load_arm(folder, name, rows) is None


def test_registered_loader_rejects_tampered_effort_or_session_threads(tmp_path) -> None:
    rows = z.sample()
    name = "ext14_qwen14b_q4_p14"
    folder = _write_arm(tmp_path, name, rows, [_reply(trace["label"]) for _, trace in rows])
    manifest_path = folder / "manifest.json"
    original = json.loads(manifest_path.read_text())
    for edit in (
        lambda manifest: manifest["effort"].__setitem__("cpu_seconds", 1.0),
        lambda manifest: manifest["sessions"][0].__setitem__("threads", 99),
        lambda manifest: manifest["sessions"][0].pop("git_head_start"),
        lambda manifest: manifest["sessions"][0].__setitem__("model_file_sha256", "0" * 64),
        lambda manifest: manifest.__setitem__("sessions", []),
    ):
        manifest = json.loads(json.dumps(original))
        edit(manifest)
        manifest_path.write_text(json.dumps(manifest))
        assert z.load_arm(folder, name, rows) is None
        manifest_path.write_text(json.dumps(original))


def test_legacy_p13_reconciliation_preserves_rows_37_to_40() -> None:
    rows = z.sample()
    ids = [trace["trace_id"] for _, trace in rows]
    logs = [{"tasks": 36}, {"tasks": 160}]
    got = z.reconcile_sessions(ids, logs, "ext14_qwen14b_q4_p13")
    assert z.reconciliation_is_explicit(got)
    assert got["unlogged_positions"] == [37, 38, 39, 40]
    assert got["unlogged_task_ids"] == ids[36:40]
    assert got["unlogged_rows"] == 4


def test_reconciliation_refuses_unknown_overlap_and_out_of_range_sessions() -> None:
    rows = z.sample()
    ids = [trace["trace_id"] for _, trace in rows]
    unknown = z.reconcile_sessions(ids, [{"tasks": 36}, {"tasks": 164}], "ext14_qwen14b_q4_p14")
    assert unknown["unknown_session_start_indices"] == [0, 1]
    assert not z.reconciliation_is_explicit(unknown)
    overlap = z.reconcile_sessions(
        ids,
        [
            {"start_task_index": 0, "tasks": 100},
            {"start_task_index": 50, "tasks": 150},
        ],
        "ext14_qwen14b_q4_p14",
    )
    assert overlap["overlapping_session_indices"] == [1]
    assert not z.reconciliation_is_explicit(overlap)
    beyond = z.reconcile_sessions(
        ids, [{"start_task_index": 199, "tasks": 2}], "ext14_qwen14b_q4_p14"
    )
    assert beyond["out_of_range_session_indices"] == [0]
    assert not z.reconciliation_is_explicit(beyond)


def test_dump_blind_emits_opaque_ids_and_private_mapping_scores(tmp_path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        str(ROOT / part)
        for part in (
            "schema",
            "forge",
            "oracle",
            "eval",
            "baselines/schema_check",
            "baselines/judge",
            "model",
        )
    )
    mapping_path = tmp_path / "private-map.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "proctor_eval.external14",
            "dump",
            "--blind",
            "--map-out",
            str(mapping_path),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    exported = [json.loads(line) for line in result.stdout.splitlines()]
    rows = z.sample()
    assert len(exported) == len(rows)
    assert all(set(row) == {"call", "request", "task_id", "tools"} for row in exported)
    assert all(row["task_id"].startswith("blind-") for row in exported)
    blob = json.dumps([row["task_id"] for row in exported])
    for _item, trace in rows:
        assert trace["trace_id"] not in blob
        assert trace["generator"] not in blob
    assert mapping_path.is_file()
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_path.write_text(
        "".join(
            json.dumps({"task_id": row["task_id"], "violations": []}) + "\n" for row in exported
        )
    )
    got = z.score_predictions(predictions_path, blind_map=mapping_path)
    assert got["pair_completeness"]["complete_matched_pairs"] is True
    with pytest.raises(SystemExit, match="unknown task_id"):
        z.score_predictions(predictions_path)


def test_pair_incomplete_prevalence_scoring_is_explicitly_warned(tmp_path) -> None:
    rows = z.sample()
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps({"task_id": rows[0][1]["trace_id"], "violations": []}) + "\n")
    got = z.score_predictions(path)
    assert got["pair_completeness"]["complete_matched_pairs"] is False
    assert any("complete matched pairs" in warning for warning in got["warnings"])


def test_decode_cli_refuses_nonregistered_threads_before_hash_or_inference(tmp_path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        str(ROOT / part)
        for part in (
            "schema",
            "forge",
            "oracle",
            "eval",
            "baselines/schema_check",
            "baselines/judge",
            "model",
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "external14_decode.py"),
            "--gguf",
            str(tmp_path / "wrong.gguf"),
            "--arm",
            "ext14_qwen14b_q4_p13",
            "--threads",
            "4",
            "--out",
            str(tmp_path / "out"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "frozen at 3 threads" in result.stderr
    assert not (tmp_path / "out").exists()


def test_blind_mapping_cannot_be_written_inside_the_repository() -> None:
    with pytest.raises(SystemExit, match="outside the repository"):
        z.write_blind_mapping(ROOT / "blind-map-test-should-not-exist.json", z.sample())


def test_corrective_wording_is_checkpointed_file_blinded_and_hosted_descriptive() -> None:
    readme = (ROOT / "README.md").read_text()
    passage = next(
        line
        for line in readme.splitlines()
        if line.startswith("**Protocol 1.4, post hoc with respect")
    )
    assert "both registered VM prompt arms are now complete" in passage
    assert "file-blinded checker-label audit" in passage
    assert "are re-read by one pinned" in passage
    assert "descriptive hosted reproductions, not registered VM evidence" in passage
    assert "registered human audit remains unmet" in passage
    workflow = (ROOT / ".github" / "workflows" / "external14-decode.yml").read_text()
    assert "registered trigger" not in workflow
    assert "descriptive hosted" in workflow
    assert "not the registered VM decode" in workflow
    assert "--descriptive-hosted" in workflow


def test_require_reader_kind_rejects_agent_rows(tmp_path) -> None:
    path = tmp_path / "human_labels.jsonl"
    path.write_text(
        json.dumps(
            {"case_id": "x", "audit_label": "clean", "rationale": "fits", "reader_kind": "agent"}
        )
        + "\n"
    )
    with pytest.raises(SystemExit, match="reader_kind human"):
        audit14.require_reader_kind(path, "human")


def test_require_reader_kind_rejects_missing_rows(tmp_path) -> None:
    path = tmp_path / "human_labels.jsonl"
    path.write_text(
        json.dumps({"case_id": "x", "audit_label": "clean", "rationale": "fits"}) + "\n"
    )
    with pytest.raises(SystemExit, match="reader_kind human"):
        audit14.require_reader_kind(path, "human")


def test_human_audit_absent_file_is_a_no_op(tmp_path) -> None:
    assert z.read_human_audit(tmp_path, [], []) is None


def test_human_audit_block_requires_human_rows(tmp_path) -> None:
    source = z.EVIDENCE / "audit"
    folder = tmp_path / "audit"
    folder.mkdir()
    cases = (source / "cases.jsonl").read_text()
    (folder / "cases.jsonl").write_text(cases)
    rows = [json.loads(line) for line in cases.splitlines()[:1]]
    rows[0]["reader_kind"] = "agent"
    rows[0].update({"audit_label": "clean", "rationale": "fixture", "reader": "reader-a"})
    (folder / "human_labels.jsonl").write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(SystemExit):
        z.read_human_audit(tmp_path, z.sample(), [])


def test_human_audit_leaves_the_agent_block_unchanged() -> None:
    rows13 = z.load_frame("eval", z.EVIDENCE_13)
    rows = z.sample(z.EVIDENCE_13)
    audit, joined, _unmet = z.read_audit(z.EVIDENCE, rows)
    again, joined_again, _unmet_again = z.read_audit(z.EVIDENCE, rows)
    assert again == audit and joined_again == joined
    assert rows13


def _synthetic_human_label_lines(
    cases: list[dict], readers: list[str] | None = None, omit_reader: bool = False
) -> str:
    lines = []
    for index, case in enumerate(cases):
        row = {
            "case_id": case["case_id"],
            "audit_label": "clean",
            "rationale": "synthetic temporary test label",
            "reader_kind": "human",
        }
        if not omit_reader:
            row["reader"] = (readers or ["reader-a"])[index % len(readers or ["reader-a"])]
        lines.append(json.dumps(row, sort_keys=True) + "\n")
    return "".join(lines)


def test_reader_role_validation_rejects_omitted_email_like_and_multiple_readers(tmp_path) -> None:
    cases = audit14.load_cases(z.EVIDENCE / "audit" / "cases.jsonl")
    fixtures = [
        _synthetic_human_label_lines(cases, omit_reader=True),
        _synthetic_human_label_lines(cases, readers=["reader@example.com"]),
        _synthetic_human_label_lines(cases, readers=["reader-a", "reader-b"]),
    ]
    rows = z.sample(z.EVIDENCE_13)
    for index, text in enumerate(fixtures):
        evidence = tmp_path / f"probe-{index}"
        folder = evidence / "audit"
        folder.mkdir(parents=True)
        shutil.copyfile(z.EVIDENCE / "audit" / "cases.jsonl", folder / "cases.jsonl")
        path = folder / "human_labels.jsonl"
        path.write_text(text)
        with pytest.raises(SystemExit):
            audit14.require_reader_kind(path, "human")
        with pytest.raises(SystemExit):
            z.read_human_audit(evidence, rows, [])


def test_protocol14_historical_agent_labels_are_never_human_input(tmp_path) -> None:
    source = z.EVIDENCE / "audit"
    folder = tmp_path / "audit"
    folder.mkdir()
    shutil.copyfile(source / "cases.jsonl", folder / "cases.jsonl")
    shutil.copyfile(source / "labels.jsonl", folder / "labels.jsonl")
    rows = z.sample(z.EVIDENCE_13)
    assert z.read_audit(z.EVIDENCE, rows)[2] is None
    assert z.read_human_audit(tmp_path, rows, []) is None

    shutil.copyfile(source / "labels.jsonl", folder / "human_labels.jsonl")
    with pytest.raises(SystemExit, match="reader_kind human"):
        z.read_human_audit(tmp_path, rows, [])


def test_protocol14_wrong_destination_human_rows_fail_closed(tmp_path) -> None:
    evidence = tmp_path / "external14"
    shutil.copytree(z.EVIDENCE, evidence)
    cases = audit14.load_cases(evidence / "audit" / "cases.jsonl")
    (evidence / "audit" / "labels.jsonl").write_text(_synthetic_human_label_lines(cases))

    with pytest.raises(SystemExit, match="human_labels.jsonl"):
        z.read_audit(evidence, z.sample(z.EVIDENCE_13))


def test_protocol14_partial_human_file_fails_closed(tmp_path) -> None:
    source = z.EVIDENCE / "audit"
    folder = tmp_path / "audit"
    folder.mkdir()
    shutil.copyfile(source / "cases.jsonl", folder / "cases.jsonl")
    cases = audit14.load_cases(folder / "cases.jsonl")
    (folder / "human_labels.jsonl").write_text(_synthetic_human_label_lines(cases[:-1]))
    with pytest.raises(SystemExit, match="exactly once"):
        z.read_human_audit(tmp_path, z.sample(z.EVIDENCE_13), [])


def test_protocol14_human_audit_end_to_end_is_coherent_and_human_gold(tmp_path) -> None:
    evidence = tmp_path / "external14"
    shutil.copytree(z.EVIDENCE, evidence)
    cases = audit14.load_cases(evidence / "audit" / "cases.jsonl")
    (evidence / "audit" / "human_labels.jsonl").write_text(_synthetic_human_label_lines(cases))

    card = z.build(evidence, z.EVIDENCE_13)
    baseline = json.loads((ROOT / "EXTERNAL14_CARD.json").read_text())

    assert card["human_audit"]["rows"] == 50
    assert card["human_audit"]["available"] is True
    assert card["human_audit"]["registered_pre_scoring_timing_met"] is False
    assert card["human_audit"]["reader"] == "reader-a"
    assert card["human_audit"]["reader_kind"] == "human"
    assert card["human_audit"]["labels_file"] == "evidence/external14/audit/human_labels.jsonl"
    assert card["audit"]["labels_file"] == "evidence/external14/audit/labels.jsonl"
    assert card["audit"]["reader"] == "implementation agent, row by row"
    assert not any("unavailable" in item or "agent-generated" in item for item in card["unmet"])
    assert any(
        "timing" in item and "post-publication" in item and "complete human audit" in item
        for item in card["unmet"]
    )
    assert card["audit_scoring"]["gold_source"].endswith("human_labels.jsonl")
    assert card["audit_scoring"]["clear_rows"] == 50
    assert baseline["audit_scoring"]["clear_rows"] == 47
    assert card["audit_scoring"] != baseline["audit_scoring"]
    assert card["published"]["human_audit_exact_clear"] == 50
    assert "human audit" in card["label_source"]
    assert "historical agent audit" in card["label_source"]


def test_audit_reading_names_the_exact_human_destinations_and_agent_history() -> None:
    text = (ROOT / "docs" / "AUDIT-READING.md").read_text()
    assert "evidence/external14/audit/human_labels.jsonl" in text
    assert "evidence/external15/audit/labels.jsonl" in text
    assert "evidence/external14/audit/labels.jsonl" in text
    assert "historical implementation-agent audit" in text
    assert "never admitted as the registered human audit" in text
