"""Protocol 1.5 harness tests: synthetic fixtures only, no fresh benchmark outcomes."""

import hashlib
import itertools
import json
import os
from pathlib import Path

import pytest
from proctor_eval import audit14, external15
from proctor_forge import external15 as forge15
from proctor_schema import Violation


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def test_xml_decode_is_the_frozen_narrow_shape() -> None:
    assert forge15.decode_calls(
        '<tool_call>[{"name":"uber.ride","arguments":{"loc":"x","time":600}}]</tool_call>'
    ) == [{"tool": "uber.ride", "args": {"loc": "x", "time": 600}}]
    assert forge15.decode_calls("<tool_call>{not json}</tool_call>") is None
    assert forge15.decode_calls("plain text") is None


def test_cluster_merge_merges_exact_duplicate_text_across_scenarios() -> None:
    items = [
        {"item_id": "live_simple_0-0-0", "question": "same"},
        {"item_id": "live_simple_1-0-1", "question": "same"},
        {"item_id": "live_simple_2-1-0", "question": "same"},
        {"item_id": "live_simple_3-2-0", "question": "other"},
    ]
    forge15._merge_clusters(items)
    assert items[0]["cluster_id"] == items[2]["cluster_id"] == "live_simple:0"
    assert items[1]["cluster_id"] == "live_simple:0"
    assert items[3]["cluster_id"] == "live_simple:2"


def test_cluster_merge_unions_live_simple_9_and_10_in_arrival_order() -> None:
    items = [
        {"item_id": "live_simple_32-9-0", "question": "same"},
        {"item_id": "live_simple_33-10-0", "question": "same"},
    ]
    forge15._merge_clusters(items)
    assert [item["cluster_id"] for item in items] == ["live_simple:10", "live_simple:10"]


def test_cluster_merge_is_permutation_invariant() -> None:
    base = [
        {"item_id": "live_simple_32-9-0", "question": "same"},
        {"item_id": "live_simple_33-10-0", "question": "same"},
        {"item_id": "live_simple_34-10-1", "question": "same"},
        {"item_id": "live_simple_35-11-0", "question": "other"},
    ]
    want_items = [dict(item) for item in base]
    forge15._merge_clusters(want_items)
    want = {item["item_id"]: item["cluster_id"] for item in want_items}
    for order in itertools.permutations(base):
        items = [dict(item) for item in order]
        forge15._merge_clusters(items)
        assert {item["item_id"]: item["cluster_id"] for item in items} == want


def test_cluster_merge_is_transitive_across_exact_text_links() -> None:
    items = [
        {"item_id": "live_simple_32-9-0", "question": "first"},
        {"item_id": "live_simple_33-10-0", "question": "first"},
        {"item_id": "live_simple_34-10-1", "question": "second"},
        {"item_id": "live_simple_35-11-0", "question": "second"},
    ]
    forge15._merge_clusters(items)
    assert {item["cluster_id"] for item in items} == {"live_simple:10"}


def test_cluster_merge_repeated_scenario_keys_do_not_change_the_partition() -> None:
    items = [
        {"item_id": "live_simple_32-9-0", "question": "same"},
        {"item_id": "live_simple_33-9-1", "question": "same"},
        {"item_id": "live_simple_34-10-0", "question": "same"},
        {"item_id": "live_simple_35-10-1", "question": "same"},
    ]
    forge15._merge_clusters(items)
    assert {item["cluster_id"] for item in items} == {"live_simple:10"}


def test_ratio_loss_is_severity_weighted_fp_plus_r_fn() -> None:
    gold = [Violation.model_validate({"class": "wrong_tool", "severity": "MED", "call_index": 0})]
    pred = [Violation.model_validate({"class": "schema_break", "severity": "LOW", "call_index": 0})]
    assert external15.ratio_loss(gold, pred, external15.Fraction(3)) == 7
    assert external15.ratio_loss(gold, [], external15.Fraction(1, 2)) == 1


def _synthetic_source(root: Path) -> None:
    tool = {
        "name": "get_weather",
        "description": "Get weather.",
        "parameters": {
            "type": "dict",
            "required": ["city"],
            "properties": {"city": {"type": "string"}},
        },
    }
    question = [[{"role": "user", "content": "What is the weather in Paris?"}]]
    row = {"id": "live_simple_0-0-0", "question": question, "function": [tool]}
    _write_jsonl(root / "questions" / "BFCL_v4_live_simple.json", [row])
    _write_jsonl(root / "questions" / "BFCL_v4_live_multiple.json", [])
    _write_jsonl(
        root / "questions" / "possible_answer" / "BFCL_v4_live_simple.json",
        [{"id": row["id"], "ground_truth": [{"get_weather": {"city": ["Paris"]}}]}],
    )
    _write_jsonl(root / "questions" / "possible_answer" / "BFCL_v4_live_multiple.json", [])
    for category in ("simple", "multiple"):
        _write_jsonl(root / "overlap_reference_v3" / f"BFCL_v3_{category}.json", [])
    for generator in forge15.GENERATORS:
        for category in forge15.CATEGORIES:
            result_rows = []
            score_rows = []
            if category == "live_simple" and generator in forge15.GENERATORS[:2]:
                failed = generator == forge15.GENERATORS[1]
                call_name = "other_tool" if failed else "get_weather"
                result_rows = [
                    {
                        "id": row["id"],
                        "result": [{call_name: json.dumps({"city": "Paris"})}],
                    }
                ]
                if failed:
                    score_rows = [
                        {
                            "id": row["id"],
                            "error": ["wrong function"],
                            "error_type": "simple_function_checker:wrong_func_name",
                            "model_result_decoded": [{call_name: {"city": "Paris"}}],
                            "prompt": {"question": question},
                        }
                    ]
            base = root / "results" / forge15.SNAPSHOT
            _write_jsonl(
                base / "result" / generator / "live" / f"BFCL_v4_{category}_result.json",
                result_rows,
            )
            _write_jsonl(
                base / "score" / generator / "live" / f"BFCL_v4_{category}_score.json",
                score_rows,
            )


def test_frame_builder_and_pair_selection_on_synthetic_rows(tmp_path: Path) -> None:
    _synthetic_source(tmp_path)
    frame = forge15.build(tmp_path)
    assert len(frame["items"]) == 1
    assert [trace["label"] for trace in frame["traces"]] == ["clean", "wrong_tool"]
    assert frame["traces"][0]["cluster_id"] == "live_simple:0"
    rows = [(frame["items"][0], trace) for trace in frame["traces"]]
    sample = external15.matched_sample(rows)
    assert [trace["label"] for _, trace in sample] == ["clean", "wrong_tool"] or [
        trace["label"] for _, trace in sample
    ] == ["wrong_tool", "clean"]
    assert external15.sample_composition(sample)["complete_pairs"] is True
    control = external15.flag_length_pair_control(sample)
    assert control["pairs"] == 1
    assert control["ties"] == 1


def test_load_arm_missing_is_a_structured_reason(tmp_path: Path) -> None:
    got, reasons = external15.load_arm(tmp_path / "missing", "ext15_qwen14b_q4_p13", [])
    assert got is None
    assert reasons == ["manifest.json and completions.jsonl are not both present"]


def test_exact_sign_p_is_not_rounded_to_zero() -> None:
    p = external15.exact_sign_p_unrounded(100, 0)
    assert 0 < p < 1e-25


def test_strict_loader_accepts_exact_binding_and_refuses_tamper(tmp_path, monkeypatch) -> None:
    item = {"item_id": "i", "question": "q", "tools": [], "cluster_id": "c"}
    trace = {
        "item_id": "i",
        "trace_id": "t1",
        "cluster_id": "c",
        "label": "clean",
        "generator": "g",
        "call": {"tool": "t", "args": {}},
        "checker_error_type": None,
    }
    rows = [(item, trace)]
    folder = tmp_path / "arm"
    folder.mkdir()
    completion = {"completion": '{"violations":[]}', "task_id": "t1"}
    raw = (json.dumps(completion, sort_keys=True) + "\n").encode()
    (folder / "completions.jsonl").write_bytes(raw)
    frame_sha = {"dropped": "d-hash", "items": "i-hash", "traces": "t-hash"}
    monkeypatch.setattr(external15, "frame_hashes", lambda *args: frame_sha)
    monkeypatch.setattr(external15, "source_manifest_sha256", lambda *args: "source-hash")
    prompt_id = external15.MODEL_ARMS["ext15_qwen14b_q4_p13"]
    prompt = external15.PROMPTS[prompt_id]
    session = {
        "completion_tokens": 2,
        "cpu_seconds": 1.0,
        "decoding": dict(external15.REGISTERED_DECODING),
        "end_task_index_exclusive": 1,
        "ended_utc": "2026-12-06T00:00:01Z",
        "first_task_id": "t1",
        "frame_sha256": frame_sha,
        "git_head_end": "h",
        "git_head_start": "h",
        "git_tree_dirty_end": False,
        "git_tree_dirty_start": False,
        "host": {
            "cpu": "cpu",
            "logical_cpus": 1,
            "machine": "x86_64",
            "node_sha256_12": "abc123abc123",
            "python": "3",
            "system": "test",
        },
        "last_task_id": "t1",
        "model_file_sha256": external15.MODEL_FILE["file_sha256"],
        "model_load_cpu_seconds": 0.1,
        "model_load_wall_seconds": 0.1,
        "niceness": 10,
        "peak_rss_mb": 1.0,
        "prompt_tokens": 3,
        "runtime": external15.REGISTERED_RUNTIME,
        "start_task_index": 0,
        "started_utc": "2026-12-06T00:00:00Z",
        "tasks": 1,
        "threads": 3,
        "wall_seconds": 1.0,
    }
    import hashlib

    reconciliation = external15.reconcile_sessions(["t1"], [session], "ext15_qwen14b_q4_p13")
    manifest = {
        "arm": "ext15_qwen14b_q4_p13",
        "completions_sha256": hashlib.sha256(raw).hexdigest(),
        "decoding": {
            **external15.REGISTERED_DECODING,
            "prefix_cache": external15.PREFIX_CACHE_METADATA,
            "response_schema_sha256": external15.schema_sha(prompt["schema"]),
        },
        "effort": {
            "completion_tokens": 2,
            "cpu_seconds": 1.0,
            "gpu": None,
            "model_load_cpu_seconds": 0.1,
            "model_load_wall_seconds": 0.1,
            "peak_rss_mb": 1.0,
            "prompt_tokens": 3,
            "sessions": 1,
            "unlogged_rows": 0,
            "usd": 0,
            "wall_seconds": 1.0,
        },
        "effort_reconciliation": reconciliation,
        "evidence_role": external15.REGISTERED_EVIDENCE_ROLE,
        "frame_sha256": frame_sha,
        "model": external15.MODEL_FILE,
        "model_file_sha256": external15.MODEL_FILE["file_sha256"],
        "n": 1,
        "prompt": {
            "id": prompt_id,
            "system_sha256": external15.system_sha(prompt["system"]),
            "version": prompt["version"],
        },
        "protocol": "1.5",
        "runtime": external15.REGISTERED_RUNTIME,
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
        "decode_task_list_sha256": external15.DECODE_TASKS_SHA256,
        "sessions": [session],
        "source_manifest_sha256": "source-hash",
        "split": "eval",
        "task_list_sha256": external15.task_list_sha256(rows),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    (folder / "sessions.jsonl").write_text(json.dumps(session, sort_keys=True) + "\n")
    got, reasons = external15.load_arm(folder, "ext15_qwen14b_q4_p13", rows)
    assert reasons == []
    assert got is not None and got[1] == ['{"violations":[]}']

    def load_variant(session_delta: dict, manifest_delta: dict | None = None) -> list[str]:
        changed_session = {**session, **session_delta}
        changed_manifest = {
            **manifest,
            **(manifest_delta or {}),
            "sessions": [changed_session],
        }
        (folder / "manifest.json").write_text(json.dumps(changed_manifest, sort_keys=True))
        (folder / "sessions.jsonl").write_text(json.dumps(changed_session, sort_keys=True) + "\n")
        _got, variant_reasons = external15.load_arm(folder, "ext15_qwen14b_q4_p13", rows)
        return variant_reasons

    assert "binding failed: session_provenance" in load_variant({"niceness": 0})
    assert "binding failed: session_provenance" in load_variant({"git_tree_dirty_start": True})
    assert "binding failed: session_provenance" in load_variant({"git_head_end": "other"})
    assert "binding failed: session_provenance" in load_variant(
        {"runtime": {**external15.REGISTERED_RUNTIME, "llama_cpp_python": "0.0.0"}}
    )
    assert "binding failed: session_provenance" in load_variant(
        {"runtime": {**external15.REGISTERED_RUNTIME, "cpu_mode": "gpu"}}
    )
    assert "binding failed: session_provenance" in load_variant(
        {"decoding": {**external15.REGISTERED_DECODING, "n_gpu_layers": 1}}
    )
    assert "binding failed: session_provenance" in load_variant(
        {"decoding": {**external15.REGISTERED_DECODING, "threads": 4}}
    )
    hostless = dict(session["host"])
    hostless.pop("node_sha256_12")
    assert "binding failed: session_provenance" in load_variant({"host": hostless})
    assert "binding failed: runtime" in load_variant(
        {}, {"runtime": {**external15.REGISTERED_RUNTIME, "llama_cpp_python": "0.0.0"}}
    )
    empty_resume_session = {
        **session,
        "end_task_index_exclusive": 1,
        "first_task_id": None,
        "last_task_id": None,
        "start_task_index": 1,
        "tasks": 0,
    }
    assert external15._session_provenance_bound(
        [session, empty_resume_session], 3, ["t1"], frame_sha
    )
    other_host = {**empty_resume_session, "host": {**session["host"], "node_sha256_12": "other"}}
    assert not external15._session_provenance_bound([session, other_host], 3, ["t1"], frame_sha)
    other_head = {**empty_resume_session, "git_head_start": "other", "git_head_end": "other"}
    assert not external15._session_provenance_bound([session, other_head], 3, ["t1"], frame_sha)

    (folder / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    (folder / "sessions.jsonl").write_text(json.dumps(session, sort_keys=True) + "\n")
    original_sessions = (folder / "sessions.jsonl").read_bytes()
    (folder / "sessions.jsonl").write_text(
        json.dumps({**session, "cpu_seconds": 99.0}, sort_keys=True) + "\n"
    )
    got, reasons = external15.load_arm(folder, "ext15_qwen14b_q4_p13", rows)
    assert got is None
    assert "binding failed: session_log" in reasons
    (folder / "sessions.jsonl").write_bytes(original_sessions)

    (folder / "foreign.txt").write_text("foreign")
    got, reasons = external15.load_arm(folder, "ext15_qwen14b_q4_p13", rows)
    assert got is None
    assert any("foreign artifact entries" in reason and "file" in reason for reason in reasons)
    (folder / "foreign.txt").unlink()

    (folder / "foreign_dir").mkdir()
    got, reasons = external15.load_arm(folder, "ext15_qwen14b_q4_p13", rows)
    assert got is None
    assert any("foreign artifact entries" in reason and "directory" in reason for reason in reasons)
    (folder / "foreign_dir").rmdir()

    foreign_decoding = json.loads((folder / "manifest.json").read_text())
    foreign_decoding["decoding"]["top_p"] = 0.1
    (folder / "manifest.json").write_text(json.dumps(foreign_decoding, sort_keys=True))
    got, reasons = external15.load_arm(folder, "ext15_qwen14b_q4_p13", rows)
    assert got is None
    assert "binding failed: decoding" in reasons
    foreign_decoding["decoding"].pop("top_p")
    (folder / "manifest.json").write_text(json.dumps(foreign_decoding, sort_keys=True))


def _write_strict_p13_artifact(folder: Path) -> tuple[list, dict, dict]:
    """A one-row synthetic artifact satisfying every label-free strict binding."""
    folder.mkdir(parents=True)
    task_id = "t1"
    item = {"item_id": "i", "question": "q", "tools": [], "cluster_id": "c"}
    trace = {
        "item_id": "i",
        "trace_id": task_id,
        "cluster_id": "c",
        "label": "clean",
        "generator": "g",
        "call": {"tool": "t", "args": {}},
        "checker_error_type": None,
    }
    rows = [(item, trace)]
    completion = {"completion": '{"violations":[]}', "task_id": task_id}
    raw = (json.dumps(completion, sort_keys=True) + "\n").encode()
    (folder / "completions.jsonl").write_bytes(raw)
    prompt_id = external15.MODEL_ARMS["ext15_qwen14b_q4_p13"]
    prompt = external15.PROMPTS[prompt_id]
    session = {
        "completion_tokens": 2,
        "cpu_seconds": 1.0,
        "decoding": dict(external15.REGISTERED_DECODING),
        "end_task_index_exclusive": 1,
        "ended_utc": "2026-12-06T00:00:01Z",
        "first_task_id": task_id,
        "frame_sha256": external15.REGISTERED_FRAME_HASHES,
        "git_head_end": "h",
        "git_head_start": "h",
        "git_tree_dirty_end": False,
        "git_tree_dirty_start": False,
        "host": {
            "cpu": "cpu",
            "logical_cpus": 1,
            "machine": "x86_64",
            "node_sha256_12": "abc123abc123",
            "python": "3",
            "system": "test",
        },
        "last_task_id": task_id,
        "model_file_sha256": external15.MODEL_FILE["file_sha256"],
        "model_load_cpu_seconds": 0.1,
        "model_load_wall_seconds": 0.1,
        "niceness": 10,
        "peak_rss_mb": 1.0,
        "prompt_tokens": 3,
        "runtime": external15.REGISTERED_RUNTIME,
        "start_task_index": 0,
        "started_utc": "2026-12-06T00:00:00Z",
        "tasks": 1,
        "threads": 3,
        "wall_seconds": 1.0,
    }
    reconciliation = external15.reconcile_sessions(
        [task_id], [session], "ext15_qwen14b_q4_p13", allow_legacy=False
    )
    manifest = {
        "arm": "ext15_qwen14b_q4_p13",
        "completions_sha256": hashlib.sha256(raw).hexdigest(),
        "decode_task_list_sha256": external15.DECODE_TASKS_SHA256,
        "decoding": {
            **external15.REGISTERED_DECODING,
            "prefix_cache": external15.PREFIX_CACHE_METADATA,
            "response_schema_sha256": external15.schema_sha(prompt["schema"]),
        },
        "effort": {
            "completion_tokens": 2,
            "cpu_seconds": 1.0,
            "gpu": None,
            "model_load_cpu_seconds": 0.1,
            "model_load_wall_seconds": 0.1,
            "peak_rss_mb": 1.0,
            "prompt_tokens": 3,
            "sessions": 1,
            "unlogged_rows": 0,
            "usd": 0,
            "wall_seconds": 1.0,
        },
        "effort_reconciliation": reconciliation,
        "evidence_role": external15.REGISTERED_EVIDENCE_ROLE,
        "frame_sha256": external15.REGISTERED_FRAME_HASHES,
        "model": external15.MODEL_FILE,
        "model_file_sha256": external15.MODEL_FILE["file_sha256"],
        "n": 1,
        "prompt": {
            "id": prompt_id,
            "system_sha256": external15.system_sha(prompt["system"]),
            "version": prompt["version"],
        },
        "protocol": "1.5",
        "runtime": external15.REGISTERED_RUNTIME,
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
        "sessions": [session],
        "source_manifest_sha256": external15.REGISTERED_SOURCE_MANIFEST_SHA256,
        "split": "eval",
        "task_list_sha256": external15.task_ids_sha256([task_id]),
    }
    _rewrite_strict_p13_artifact(folder, manifest, [session])
    return rows, manifest, session


def _rewrite_strict_p13_artifact(folder: Path, manifest: dict, sessions: list[dict]) -> None:
    manifest = {**manifest, "sessions": sessions}
    (folder / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    (folder / "sessions.jsonl").write_text(
        "".join(json.dumps(session, sort_keys=True) + "\n" for session in sessions)
    )


def _loader_and_predecessor_reasons(folder: Path, rows: list) -> tuple[list[str], list[str]]:
    import external15_decode

    _got, loader_reasons = external15.load_arm(folder, "ext15_qwen14b_q4_p13", rows)
    predecessor_reasons, _manifest = external15_decode.predecessor_reasons(folder, ["t1"])
    return loader_reasons, predecessor_reasons


def test_preinference_predecessor_gate_uses_the_same_strict_artifact_boundary(
    tmp_path: Path,
) -> None:
    import external15_decode

    folder = tmp_path / "valid"
    _rows, _manifest, _session = _write_strict_p13_artifact(folder)
    reasons, predecessor = external15_decode.predecessor_reasons(folder, ["t1"])
    assert reasons == []
    assert predecessor is not None

    foreign_key = tmp_path / "foreign-key"
    rows, manifest, _session = _write_strict_p13_artifact(foreign_key)
    manifest["decoding"]["top_p"] = 0.1
    _rewrite_strict_p13_artifact(foreign_key, manifest, manifest["sessions"])
    loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(foreign_key, rows)
    assert "binding failed: decoding" in loader_reasons
    assert any("binding failed: decoding" in reason for reason in predecessor_reasons)

    for case in ("foreign-file", "foreign-directory"):
        artifact = tmp_path / case
        rows, _manifest, _session = _write_strict_p13_artifact(artifact)
        if case == "foreign-file":
            (artifact / "foreign.txt").write_text("foreign")
        else:
            (artifact / "foreign_dir").mkdir()
        loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(artifact, rows)
        assert any("foreign artifact entries" in reason for reason in loader_reasons)
        assert any("foreign artifact entries" in reason for reason in predecessor_reasons)


def test_artifact_scan_classifies_symlinks_directories_and_nonregular_entries_fail_closed(
    tmp_path: Path,
) -> None:
    cases = {}
    broken = tmp_path / "broken"
    rows, _manifest, _session = _write_strict_p13_artifact(broken)
    (broken / "broken-link").symlink_to("absent-target")
    cases["broken symlink"] = (broken, rows, "broken-link (broken symlink)")

    linked_file = tmp_path / "linked-file"
    rows, _manifest, _session = _write_strict_p13_artifact(linked_file)
    target = tmp_path / "target.txt"
    target.write_text("foreign")
    (linked_file / "linked-file").symlink_to(target)
    cases["symlink"] = (linked_file, rows, "linked-file (symlink)")

    linked_dir = tmp_path / "linked-dir"
    rows, _manifest, _session = _write_strict_p13_artifact(linked_dir)
    real_dir = tmp_path / "real-dir"
    real_dir.mkdir()
    (linked_dir / "linked-dir").symlink_to(real_dir, target_is_directory=True)
    cases["directory symlink"] = (linked_dir, rows, "linked-dir (symlink)")

    fifo_case = tmp_path / "fifo"
    rows, _manifest, _session = _write_strict_p13_artifact(fifo_case)
    os.mkfifo(fifo_case / "fifo-entry")
    cases["fifo"] = (fifo_case, rows, "fifo-entry (nonregular entry)")

    nested = tmp_path / "nested"
    rows, _manifest, _session = _write_strict_p13_artifact(nested)
    foreign_dir = nested / "foreign-dir"
    foreign_dir.mkdir()
    (foreign_dir / "nested-broken").symlink_to("absent-target")
    cases["recursive broken symlink"] = (
        nested,
        rows,
        "foreign-dir/nested-broken (broken symlink)",
    )

    for _name, (folder, rows, fragment) in cases.items():
        got, reasons = external15.load_arm(folder, "ext15_qwen14b_q4_p13", rows)
        assert got is None
        assert any("foreign artifact entries" in reason for reason in reasons)
        assert any(fragment in reason for reason in reasons)

    root_target = tmp_path / "root-target"
    rows, _manifest, _session = _write_strict_p13_artifact(root_target)
    root_link = tmp_path / "root-link"
    root_link.symlink_to(root_target, target_is_directory=True)
    got, reasons = external15.load_arm(root_link, "ext15_qwen14b_q4_p13", rows)
    assert got is None
    assert "arm folder itself is a symlink, not a canonical artifact directory" in reasons


def test_strict_evidence_json_rejects_duplicate_keys_independent_of_order(tmp_path: Path) -> None:
    for case in ("invalid-first", "valid-first"):
        folder = tmp_path / case
        rows, _manifest, _session = _write_strict_p13_artifact(folder)
        path = folder / "manifest.json"
        needle = '"temperature": 0.0'
        replacement = (
            '"temperature": 999.0, "temperature": 0.0'
            if case == "invalid-first"
            else '"temperature": 0.0, "temperature": 999.0'
        )
        path.write_text(path.read_text().replace(needle, replacement, 1))
        loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
        assert any("duplicate JSON object key" in reason for reason in loader_reasons)
        assert any("duplicate JSON object key" in reason for reason in predecessor_reasons)

    folder = tmp_path / "duplicate-session-key"
    rows, _manifest, _session = _write_strict_p13_artifact(folder)
    path = folder / "sessions.jsonl"
    path.write_text(path.read_text().replace('"tasks": 1', '"tasks": 0, "tasks": 1', 1))
    loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
    assert any("duplicate JSON object key" in reason for reason in loader_reasons)
    assert any("duplicate JSON object key" in reason for reason in predecessor_reasons)

    folder = tmp_path / "duplicate-completion-key"
    rows, _manifest, _session = _write_strict_p13_artifact(folder)
    path = folder / "completions.jsonl"
    path.write_text(
        path.read_text().replace('"task_id": "t1"', '"task_id": "bad", "task_id": "t1"', 1)
    )
    loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
    assert any("duplicate JSON object key" in reason for reason in loader_reasons)
    assert any("duplicate JSON object key" in reason for reason in predecessor_reasons)

    folder = tmp_path / "nonstandard-constant"
    rows, _manifest, _session = _write_strict_p13_artifact(folder)
    path = folder / "manifest.json"
    path.write_text(path.read_text().replace('"temperature": 0.0', '"temperature": NaN', 1))
    loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
    assert any("nonstandard JSON constant" in reason for reason in loader_reasons)
    assert any("nonstandard JSON constant" in reason for reason in predecessor_reasons)


def test_manifest_session_log_equality_is_type_sensitive(tmp_path: Path) -> None:
    folder = tmp_path / "type-ambiguous-session-log"
    rows, _manifest, session = _write_strict_p13_artifact(folder)
    changed = dict(session)
    changed["tasks"] = True
    (folder / "sessions.jsonl").write_text(json.dumps(changed, sort_keys=True) + "\n")
    loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
    assert "binding failed: session_log" in loader_reasons
    assert any("binding failed: session_log" in reason for reason in predecessor_reasons)
    assert not external15.strict_json_value_equal(True, 1)
    assert not external15.strict_json_value_equal(1.0, 1)


def test_decoding_metadata_is_fixed_scalar_schema_not_a_foreign_channel(tmp_path: Path) -> None:
    for key, value in (
        ("prefix_cache", {"top_p": 0.1, "foreign": "channel"}),
        ("response_schema_sha256", {"foreign": "channel"}),
    ):
        folder = tmp_path / key
        rows, manifest, _session = _write_strict_p13_artifact(folder)
        manifest["decoding"][key] = value
        _rewrite_strict_p13_artifact(folder, manifest, manifest["sessions"])
        loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
        assert "binding failed: decoding" in loader_reasons
        assert any("binding failed: decoding" in reason for reason in predecessor_reasons)

    folder = tmp_path / "missing-metadata"
    rows, manifest, _session = _write_strict_p13_artifact(folder)
    manifest["decoding"].pop("prefix_cache")
    _rewrite_strict_p13_artifact(folder, manifest, manifest["sessions"])
    loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
    assert "binding failed: decoding" in loader_reasons
    assert any("binding failed: decoding" in reason for reason in predecessor_reasons)


def test_registered_decoding_parameters_require_exact_scalar_types(tmp_path: Path) -> None:
    for key, value in (
        ("max_tokens", 200.0),
        ("n_gpu_layers", False),
        ("sampler_seed", False),
        ("temperature", 0),
        ("threads", 3.0),
        ("n_threads_batch", 3.0),
    ):
        folder = tmp_path / f"type-{key}"
        rows, manifest, _session = _write_strict_p13_artifact(folder)
        manifest["decoding"][key] = value
        _rewrite_strict_p13_artifact(folder, manifest, manifest["sessions"])
        loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
        assert "binding failed: decoding" in loader_reasons
        assert any("binding failed: decoding" in reason for reason in predecessor_reasons)


def test_session_decoding_metadata_is_bound_to_the_same_fixed_values(tmp_path: Path) -> None:
    for key, value in (
        ("prefix_cache", {"foreign": "channel"}),
        ("response_schema_sha256", "0" * 64),
    ):
        folder = tmp_path / ("session-" + key)
        rows, manifest, session = _write_strict_p13_artifact(folder)
        changed = {**session, "decoding": {**session["decoding"], key: value}}
        _rewrite_strict_p13_artifact(folder, manifest, [changed])
        loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
        assert "binding failed: session_provenance" in loader_reasons
        assert any("binding failed: session_provenance" in reason for reason in predecessor_reasons)


def test_session_provenance_rejects_noncanonical_malformed_and_misordered_times(
    tmp_path: Path,
) -> None:
    for case, started, ended in (
        ("malformed", "not-a-time", "also-not-a-time"),
        ("noncanonical", "2026-12-06T0:00:00Z", "2026-12-06T00:00:01Z"),
        ("inverted", "2026-12-06T00:00:01Z", "2026-12-06T00:00:00Z"),
        ("nonempty-equal", "2026-12-06T00:00:00Z", "2026-12-06T00:00:00Z"),
    ):
        folder = tmp_path / case
        rows, manifest, session = _write_strict_p13_artifact(folder)
        changed = {**session, "started_utc": started, "ended_utc": ended}
        _rewrite_strict_p13_artifact(folder, manifest, [changed])
        loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
        assert "binding failed: session_provenance" in loader_reasons
        assert any("binding failed: session_provenance" in reason for reason in predecessor_reasons)


def test_session_task_positions_require_exact_integer_types(tmp_path: Path) -> None:
    for key, value in (
        ("start_task_index", "0"),
        ("end_task_index_exclusive", 1.0),
        ("tasks", True),
    ):
        folder = tmp_path / f"position-{key}"
        rows, manifest, session = _write_strict_p13_artifact(folder)
        changed = {**session, key: value}
        _rewrite_strict_p13_artifact(folder, manifest, [changed])
        loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
        assert "binding failed: session_provenance" in loader_reasons
        assert any("binding failed: session_provenance" in reason for reason in predecessor_reasons)


def test_predecessor_gate_cannot_hide_a_malformed_final_session_timestamp(tmp_path: Path) -> None:
    folder = tmp_path / "hidden-final"
    rows, manifest, session = _write_strict_p13_artifact(folder)
    empty_final = {
        **session,
        "completion_tokens": 0,
        "cpu_seconds": 0.0,
        "end_task_index_exclusive": 1,
        "ended_utc": "",
        "first_task_id": None,
        "last_task_id": None,
        "prompt_tokens": 0,
        "start_task_index": 1,
        "started_utc": "2026-12-06T00:00:02Z",
        "tasks": 0,
        "wall_seconds": 0.0,
    }
    sessions = [session, empty_final]
    manifest["effort"]["sessions"] = 2
    manifest["effort"]["model_load_cpu_seconds"] = 0.2
    manifest["effort"]["model_load_wall_seconds"] = 0.2
    manifest["effort_reconciliation"] = external15.reconcile_sessions(
        ["t1"], sessions, "ext15_qwen14b_q4_p13", allow_legacy=False
    )
    _rewrite_strict_p13_artifact(folder, manifest, sessions)
    loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
    assert "binding failed: session_provenance" in loader_reasons
    assert any("binding failed: session_provenance" in reason for reason in predecessor_reasons)


def test_actual_p14_decode_main_gates_foreign_predecessors_before_any_import(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Harness-level no-inference probe: complete synthetic checkpoints never reach llama_cpp."""
    import external15_decode

    def write_case(case: str) -> tuple[Path, Path, Path]:
        root = tmp_path / case
        out = root / "out"
        tasks_path = root / "tasks.jsonl"
        tasks_path.parent.mkdir(parents=True)
        tasks_path.write_text(
            json.dumps({"call": {}, "question": "q", "task_id": "t1", "tools": []}, sort_keys=True)
            + "\n"
        )
        predecessor = out / "eval" / "ext15_qwen14b_q4_p13"
        _rows, manifest, session = _write_strict_p13_artifact(predecessor)
        if case == "foreign-key":
            manifest["decoding"]["top_p"] = 0.1
            _rewrite_strict_p13_artifact(predecessor, manifest, manifest["sessions"])
        elif case == "foreign-file":
            (predecessor / "foreign.txt").write_text("foreign")
        elif case == "foreign-directory":
            (predecessor / "foreign-dir").mkdir()
        elif case == "hidden-malformed-time":
            empty_final = {
                **session,
                "completion_tokens": 0,
                "cpu_seconds": 0.0,
                "end_task_index_exclusive": 1,
                "ended_utc": "",
                "first_task_id": None,
                "last_task_id": None,
                "prompt_tokens": 0,
                "start_task_index": 1,
                "started_utc": "2026-12-06T00:00:02Z",
                "tasks": 0,
                "wall_seconds": 0.0,
            }
            sessions = [session, empty_final]
            manifest["effort"]["sessions"] = 2
            manifest["effort"]["model_load_cpu_seconds"] = 0.2
            manifest["effort"]["model_load_wall_seconds"] = 0.2
            manifest["effort_reconciliation"] = external15.reconcile_sessions(
                ["t1"], sessions, "ext15_qwen14b_q4_p13", allow_legacy=False
            )
            _rewrite_strict_p13_artifact(predecessor, manifest, sessions)

        p14 = out / "eval" / "ext15_qwen14b_q4_p14"
        p14.mkdir(parents=True)
        completion = {"completion": '{"violations":[]}', "task_id": "t1"}
        (p14 / "completions.jsonl").write_text(json.dumps(completion, sort_keys=True) + "\n")
        p14_session = {
            **session,
            "started_utc": "2026-12-06T03:00:00Z",
            "ended_utc": "2026-12-06T03:00:01Z",
        }
        (p14 / "sessions.jsonl").write_text(json.dumps(p14_session, sort_keys=True) + "\n")
        gguf = root / "model.gguf"
        gguf.write_bytes(b"synthetic-no-inference")
        return out, tasks_path, gguf

    monkeypatch.setattr(
        external15_decode,
        "_llama_cpp_version",
        lambda: external15.REGISTERED_RUNTIME["llama_cpp_python"],
    )
    monkeypatch.setattr(
        external15_decode,
        "require_registered_gguf",
        lambda _path: external15.MODEL_FILE["file_sha256"],
    )
    monkeypatch.setattr(
        external15_decode, "_file_sha256", lambda _path: external15.DECODE_TASKS_SHA256
    )
    monkeypatch.setattr(os, "nice", lambda _increment: 10)

    for case in (
        "valid",
        "foreign-key",
        "foreign-file",
        "foreign-directory",
        "hidden-malformed-time",
    ):
        out, tasks_path, gguf = write_case(case)
        argv = [
            "external15_decode.py",
            "--gguf",
            str(gguf),
            "--arm",
            "ext15_qwen14b_q4_p14",
            "--tasks",
            str(tasks_path),
            "--out",
            str(out),
        ]
        monkeypatch.setattr("sys.argv", argv)
        if case == "valid":
            external15_decode.main()
            assert (out / "eval" / "ext15_qwen14b_q4_p14" / "manifest.json").is_file()
            continue
        try:
            external15_decode.main()
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError(f"{case} reached the decode continuation")
        assert "prompt_order_violation" in capsys.readouterr().err


def test_preinference_order_comparison_is_at_whole_one_second_resolution(tmp_path: Path) -> None:
    import datetime

    import external15_decode

    folder = tmp_path / "order-resolution"
    _rows, manifest, _session = _write_strict_p13_artifact(folder)
    same_second_with_microseconds = datetime.datetime(
        2026, 12, 6, 0, 0, 1, 500000, tzinfo=datetime.UTC
    )
    assert external15_decode.predecessor_order_reasons(manifest, same_second_with_microseconds)
    exact_same_second = datetime.datetime(2026, 12, 6, 0, 0, 1, tzinfo=datetime.UTC)
    assert external15_decode.predecessor_order_reasons(manifest, exact_same_second)
    next_second = datetime.datetime(2026, 12, 6, 0, 0, 2, tzinfo=datetime.UTC)
    assert external15_decode.predecessor_order_reasons(manifest, next_second) == []


def test_h16_license_object_carries_total_generator_covariance_warning() -> None:
    test = {"discordant_pairs_signed": 4, "supported": True}
    controls = {
        "flag_length": {"discordant_pairs_signed": 1},
        "rules_literal": {"discordant_pairs_signed": 2},
        "schema_only": {"discordant_pairs_signed": 3},
    }
    claim = external15.h16_claim(test, controls)
    assert claim["reader_reads_call_claim_licensed"] is True
    meaning = claim["licensed_meaning"]
    assert "all 149 primary pairs are different-generator pairs" in meaning
    assert "generator/style covariance is total" in meaning
    assert "not unqualified semantic-reading or human-correctness evidence" in meaning


def test_h16_primary_subset_is_the_frozen_same_item_same_question_subset() -> None:
    rows = external15.sample()
    subset = external15.h16_primary_rows(rows)
    assert len(subset) == 298
    assert len({trace["cluster_id"] for _, trace in subset}) == 149
    assert external15.task_list_sha256(subset) == external15.H16_PRIMARY_SUBSET_SHA256
    by_cluster = {}
    for row in subset:
        by_cluster.setdefault(row[1]["cluster_id"], []).append(row)
    assert all(
        len(group) == 2
        and group[0][1]["item_id"] == group[1][1]["item_id"]
        and group[0][0]["question"] == group[1][0]["question"]
        for group in by_cluster.values()
    )


def test_decode_tasks_are_labelless_fixed_inputs_and_match_their_hash() -> None:
    rows = external15.sample()
    path = external15.EVIDENCE / "eval" / "decode_tasks.jsonl"
    raw = path.read_bytes()
    assert raw == external15.decode_tasks_bytes(rows)
    import hashlib

    assert hashlib.sha256(raw).hexdigest() == external15.DECODE_TASKS_SHA256
    parsed = external15.load_decode_tasks(path)
    assert len(parsed) == 536
    assert all(set(row) == {"call", "question", "task_id", "tools"} for row in parsed)
    assert not any("label" in row or "generator" in row or "cluster_id" in row for row in parsed)
    assert external15.decode_task_id_sha256(parsed) == external15.task_list_sha256(rows)


def test_load_decode_tasks_refuses_a_label_field(tmp_path: Path) -> None:
    path = tmp_path / "tasks.jsonl"
    path.write_text(
        json.dumps({"call": {}, "label": "clean", "question": "q", "task_id": "t", "tools": []})
        + "\n"
    )
    try:
        external15.load_decode_tasks(path)
    except ValueError as exc:
        assert "exactly the frozen fields" in str(exc)
    else:
        raise AssertionError("a label-bearing decode task was accepted")


def test_unlogged_checkpoint_rows_fail_closed() -> None:
    import external15_decode

    failure = external15_decode.checkpoint_failure(["t1"], [], "ext15_qwen14b_q4_p13")
    assert failure is not None
    assert failure["error"] == "unlogged_rows_fail_closed"
    assert failure["reconciliation"]["unlogged_task_ids"] == ["t1"]
    covered = [{"start_task_index": 0, "tasks": 1}]
    assert external15_decode.checkpoint_failure(["t1"], covered, "ext15_qwen14b_q4_p13") is None


def test_p14_order_binding_uses_recorded_session_timestamps() -> None:
    provenance = {
        "host": {"node_sha256_12": "same-host"},
        "git_head_start": "same-head",
        "git_head_end": "same-head",
    }

    def session(started: str, ended: str, **delta: object) -> dict:
        return {
            **provenance,
            "ended_utc": ended,
            "started_utc": started,
            "tasks": 1,
            **delta,
        }

    first = {"sessions": [session("2026-12-06T01:30:00Z", "2026-12-06T02:00:00Z")]}
    before = {"sessions": [session("2026-12-06T01:00:00Z", "2026-12-06T01:00:01Z")]}
    after = {"sessions": [session("2026-12-06T03:00:00Z", "2026-12-06T03:00:01Z")]}
    equal = {"sessions": [session("2026-12-06T02:00:00Z", "2026-12-06T02:00:01Z")]}
    malformed = {"sessions": [session("not-a-time", "2026-12-06T03:00:01Z")]}
    assert external15.arm_order_reasons(first, before)
    assert external15.arm_order_reasons(first, equal)
    assert external15.arm_order_reasons(first, malformed)
    assert external15.arm_order_reasons(first, after) == []
    other_host = {
        "sessions": [
            session(
                "2026-12-06T03:00:00Z",
                "2026-12-06T03:00:01Z",
                host={"node_sha256_12": "other-host"},
            )
        ]
    }
    other_head = {
        "sessions": [
            session("2026-12-06T03:00:00Z", "2026-12-06T03:00:01Z", git_head_start="other")
        ]
    }
    host_reasons = external15.arm_order_reasons(first, other_host)
    head_reasons = external15.arm_order_reasons(first, other_head)
    assert "p13 and p14 registered sessions do not share one host identity" in host_reasons
    assert "p13 and p14 registered sessions do not share one constant git HEAD" in head_reasons


def test_p14_order_binding_cannot_hide_malformed_or_noncanonical_extrema() -> None:
    provenance = {
        "host": {"node_sha256_12": "same-host"},
        "git_head_start": "same-head",
        "git_head_end": "same-head",
    }

    def session(started: str, ended: str) -> dict:
        return {
            **provenance,
            "ended_utc": ended,
            "started_utc": started,
            "tasks": 1,
        }

    first = {
        "sessions": [
            session("2026-12-06T01:00:00Z", "2026-12-06T02:30:00Z"),
            session("2026-12-06T02:31:00Z", ""),
        ]
    }
    valid_second = {"sessions": [session("2026-12-06T03:00:00Z", "2026-12-06T03:00:01Z")]}
    assert external15.arm_order_reasons(first, valid_second)

    first_valid = {"sessions": [session("2026-12-06T01:00:00Z", "2026-12-06T02:30:00Z")]}
    noncanonical_order_violation = {
        "sessions": [
            session("2026-12-06T2:00:00Z", "2026-12-06T02:00:01Z"),
            session("2026-12-06T03:00:00Z", "2026-12-06T03:00:01Z"),
        ]
    }
    assert external15.arm_order_reasons(first_valid, noncanonical_order_violation)
    assert external15._utc_z_seconds("2026-12-06T2:00:00Z") is None
    assert external15._utc_z_seconds("2026-12-06T02:00:00Z") is not None
    assert external15._utc_z_seconds("２０２６-12-06T02:00:00Z") is None

    internal_inversion = {"sessions": [session("2026-12-06T03:00:00Z", "2026-12-06T02:59:59Z")]}
    assert external15.arm_order_reasons(first_valid, internal_inversion)
    nonempty_same_second = {"sessions": [session("2026-12-06T03:00:00Z", "2026-12-06T03:00:00Z")]}
    assert external15.arm_order_reasons(first_valid, nonempty_same_second)
    empty_same_second = session("2026-12-06T03:00:00Z", "2026-12-06T03:00:00Z")
    empty_same_second["tasks"] = 0
    assert external15.session_time_endpoints([empty_same_second]) is not None


def test_nice10_wrapper_reaches_exact_niceness_or_fails_closed(tmp_path: Path) -> None:
    import subprocess
    import sys

    probe = tmp_path / "probe.py"
    probe.write_text("import os\nprint(os.nice(0))\n")
    run = subprocess.run(
        [sys.executable, "scripts/nice10_run.py", str(probe)],
        capture_output=True,
        text=True,
        check=False,
    )
    if run.returncode == 0:
        assert run.stdout.strip() == "10"
    else:
        assert "niceness_unattainable" in run.stderr


def test_completion_rows_reject_foreign_keys_even_when_hashes_are_updated(tmp_path: Path) -> None:
    folder = tmp_path / "foreign-completion-key"
    rows, manifest, _session = _write_strict_p13_artifact(folder)
    row = {"completion": '{"violations":[]}', "operator_channel": "foreign", "task_id": "t1"}
    raw = (json.dumps(row, sort_keys=True) + "\n").encode()
    (folder / "completions.jsonl").write_bytes(raw)
    manifest["completions_sha256"] = hashlib.sha256(raw).hexdigest()
    _rewrite_strict_p13_artifact(folder, manifest, manifest["sessions"])
    loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
    assert "binding failed: completion_row_keys" in loader_reasons
    assert any("binding failed: completion_row_keys" in reason for reason in predecessor_reasons)


def test_sessions_reject_foreign_keys_even_when_logs_are_consistent(tmp_path: Path) -> None:
    folder = tmp_path / "foreign-session-key"
    rows, manifest, session = _write_strict_p13_artifact(folder)
    changed = {**session, "operator_channel": "foreign"}
    _rewrite_strict_p13_artifact(folder, manifest, [changed])
    loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
    assert "binding failed: session_provenance" in loader_reasons
    assert any("binding failed: session_provenance" in reason for reason in predecessor_reasons)


def test_cpu_effort_rejects_false_gpu_usd_and_foreign_keys(tmp_path: Path) -> None:
    for case, delta in (
        ("gpu", {"gpu": "H100"}),
        ("usd", {"usd": 999}),
        ("usd-bool", {"usd": False}),
        ("foreign", {"operator_channel": "foreign"}),
    ):
        folder = tmp_path / f"effort-{case}"
        rows, manifest, _session = _write_strict_p13_artifact(folder)
        manifest["effort"] = {**manifest["effort"], **delta}
        _rewrite_strict_p13_artifact(folder, manifest, manifest["sessions"])
        loader_reasons, predecessor_reasons = _loader_and_predecessor_reasons(folder, rows)
        assert "binding failed: effort" in loader_reasons
        assert any("binding failed: effort" in reason for reason in predecessor_reasons)


def test_checkpoint_malformed_session_json_is_structured_not_raised(tmp_path: Path) -> None:
    folder = tmp_path / "checkpoint"
    folder.mkdir()
    (folder / "completions.jsonl").write_text(
        json.dumps({"completion": '{"violations":[]}', "task_id": "t1"}, sort_keys=True) + "\n"
    )
    (folder / "sessions.jsonl").write_text("{not json\n")
    rows = [({}, {"trace_id": "t1"})]
    block = external15.checkpoint_block(folder, rows, "ext15_qwen14b_q4_p13")
    assert block is not None
    assert block["status"] == (
        "invalid checkpoint: malformed sessions.jsonl; not a result and not scored"
    )
    assert "completions_sha256" in block


def test_decode_constructor_passes_exact_thread_batch_kwargs_without_inference(
    tmp_path: Path, monkeypatch
) -> None:
    import sys
    import types

    import external15_decode

    root = tmp_path / "constructor"
    out = root / "out"
    tasks_path = root / "tasks.jsonl"
    tasks_path.parent.mkdir(parents=True)
    tasks_path.write_text(
        json.dumps({"call": {}, "question": "q", "task_id": "t1", "tools": []}, sort_keys=True)
        + "\n"
    )
    gguf = root / "model.gguf"
    gguf.write_bytes(b"synthetic-no-inference")
    calls = []

    class FakeLlama:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def create_chat_completion(self, **_kwargs):
            return {
                "choices": [{"message": {"content": '{"violations":[]}'}}],
                "usage": {"completion_tokens": 1, "prompt_tokens": 1},
            }

    fake_module = types.SimpleNamespace(Llama=FakeLlama)
    monkeypatch.setitem(sys.modules, "llama_cpp", fake_module)
    monkeypatch.setattr(
        external15_decode,
        "_llama_cpp_version",
        lambda: external15.REGISTERED_RUNTIME["llama_cpp_python"],
    )
    monkeypatch.setattr(
        external15_decode,
        "require_registered_gguf",
        lambda _path: external15.MODEL_FILE["file_sha256"],
    )
    monkeypatch.setattr(
        external15_decode, "_file_sha256", lambda _path: external15.DECODE_TASKS_SHA256
    )
    monkeypatch.setattr(external15_decode, "_git_state", lambda: ("h", False))
    monkeypatch.setattr(os, "nice", lambda _increment: 10)
    monkeypatch.setattr(
        "sys.argv",
        [
            "external15_decode.py",
            "--gguf",
            str(gguf),
            "--arm",
            "ext15_qwen14b_q4_p13",
            "--tasks",
            str(tasks_path),
            "--out",
            str(out),
        ],
    )
    external15_decode.main()
    assert len(calls) == 1
    assert calls[0] == {
        "model_path": str(gguf),
        "n_ctx": external15.REGISTERED_DECODING["n_ctx"],
        "n_gpu_layers": 0,
        "n_threads": 3,
        "n_threads_batch": 3,
        "seed": 0,
        "verbose": False,
    }
    session = json.loads((out / "eval" / "ext15_qwen14b_q4_p13" / "sessions.jsonl").read_text())
    assert "model_load_cpu_seconds" in session
    assert "model_load_wall_seconds" in session


def test_committed_round26_bytes_are_descriptive_only_and_not_strictly_admitted() -> None:
    rows = external15.sample()
    for name in external15.MODEL_ARMS:
        folder = external15.EVIDENCE / "eval" / name
        strict, strict_reasons = external15.load_arm(folder, name, rows)
        assert strict is None
        assert strict_reasons
        descriptive, descriptive_reasons = external15.load_round26_descriptive_arm(
            folder, name, rows
        )
        assert descriptive is not None
        assert descriptive_reasons == []
        scope = external15.round26_effort_scope(descriptive[0])
        assert scope["actual_thread_configuration"] == {
            "batch_prompt_processing_basis": (
                "omitted n_threads_batch in llama-cpp-python 0.3.38 defaults to the host CPU count"
            ),
            "batch_prompt_processing_threads": 8,
            "generation_threads": 3,
        }
        assert scope["model_load_cpu_seconds"] is None
        assert scope["model_load_wall_seconds"] is None


def test_round26_descriptive_loader_refuses_one_byte_drift(tmp_path: Path) -> None:
    rows = external15.sample()
    source = external15.EVIDENCE / "eval" / "ext15_qwen14b_q4_p13"
    target = tmp_path / "drifted"
    target.mkdir()
    for filename in ("completions.jsonl", "sessions.jsonl"):
        (target / filename).write_bytes((source / filename).read_bytes())
    (target / "manifest.json").write_bytes((source / "manifest.json").read_bytes() + b" ")
    got, reasons = external15.load_round26_descriptive_arm(target, "ext15_qwen14b_q4_p13", rows)
    assert got is None
    assert any("pinned demotion hashes" in reason for reason in reasons)


def test_audit_cases_byte_shape_is_exactly_checked() -> None:
    rows = external15.sample()
    path = external15.EVIDENCE / "audit" / "cases.jsonl"
    assert path.read_bytes() == external15.audit_cases_bytes(rows)


def test_audit_reader_kind_validator_accepts_only_human(tmp_path) -> None:
    path = tmp_path / "labels.jsonl"
    row = {
        "case_id": "x",
        "audit_label": "clean",
        "rationale": "fits",
        "reader": "reader-a",
        "reader_kind": "human",
    }
    path.write_text(json.dumps(row) + "\n")
    assert audit14.require_reader_kind(path, "human") == "reader-a"
    row["reader_kind"] = "agent"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(SystemExit, match="reader_kind human"):
        audit14.require_reader_kind(path, "human")


def test_kappa_of_identical_readers_is_none_when_constant() -> None:
    assert audit14._kappa(["clean", "clean"], ["clean", "clean"]) is None
    assert audit14._kappa(["clean", "wrong_tool"], ["clean", "wrong_tool"]) == 1


def test_external15_human_audit_end_to_end_at_exact_destination(tmp_path: Path) -> None:
    rows = external15.sample()
    folder = tmp_path / "audit"
    folder.mkdir()
    cases_bytes = external15.audit_cases_bytes(rows)
    (folder / "cases.jsonl").write_bytes(cases_bytes)
    labels = []
    for case in audit14.load_cases(folder / "cases.jsonl"):
        labels.append(
            {
                "case_id": case["case_id"],
                "audit_label": "clean",
                "rationale": "synthetic temporary test label",
                "reader": "reader-a",
                "reader_kind": "human",
            }
        )
    _write_jsonl(folder / "labels.jsonl", labels)
    block, unmet = external15.read_audit(tmp_path, rows)
    assert unmet is None
    assert block is not None
    assert block["rows"] == 50
    assert block["reader"] == "reader-a"
    assert block["reader_kind"] == "human"
    assert block["labels_file"] == "evidence/external15/audit/labels.jsonl"
