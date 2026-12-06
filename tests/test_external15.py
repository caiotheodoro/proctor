"""Protocol 1.5 harness tests: synthetic fixtures only, no fresh benchmark outcomes."""

import json
from pathlib import Path

from proctor_eval import external15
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
    frame_sha = {"items": "i-hash", "traces": "t-hash"}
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
            "response_schema_sha256": external15.schema_sha(prompt["schema"]),
        },
        "effort": {
            "completion_tokens": 2,
            "cpu_seconds": 1.0,
            "peak_rss_mb": 1.0,
            "prompt_tokens": 3,
            "sessions": 1,
            "unlogged_rows": 0,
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
    assert any("foreign artifact files" in reason for reason in reasons)
    (folder / "foreign.txt").unlink()

    (folder / "foreign_dir").mkdir()
    got, reasons = external15.load_arm(folder, "ext15_qwen14b_q4_p13", rows)
    assert got is None
    assert any("foreign artifact directories" in reason for reason in reasons)
    (folder / "foreign_dir").rmdir()

    foreign_decoding = json.loads((folder / "manifest.json").read_text())
    foreign_decoding["decoding"]["top_p"] = 0.1
    (folder / "manifest.json").write_text(json.dumps(foreign_decoding, sort_keys=True))
    got, reasons = external15.load_arm(folder, "ext15_qwen14b_q4_p13", rows)
    assert got is None
    assert "binding failed: decoding" in reasons
    foreign_decoding["decoding"].pop("top_p")
    (folder / "manifest.json").write_text(json.dumps(foreign_decoding, sort_keys=True))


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
    first = {"sessions": [{**provenance, "ended_utc": "2026-12-06T02:00:00Z"}]}
    before = {"sessions": [{**provenance, "started_utc": "2026-12-06T01:00:00Z"}]}
    after = {"sessions": [{**provenance, "started_utc": "2026-12-06T03:00:00Z"}]}
    equal = {"sessions": [{**provenance, "started_utc": "2026-12-06T02:00:00Z"}]}
    malformed = {"sessions": [{**provenance, "started_utc": "not-a-time"}]}
    assert external15.arm_order_reasons(first, before)
    assert external15.arm_order_reasons(first, equal)
    assert external15.arm_order_reasons(first, malformed)
    assert external15.arm_order_reasons(first, after) == []
    other_host = {
        "sessions": [
            {
                **provenance,
                "host": {"node_sha256_12": "other-host"},
                "started_utc": "2026-12-06T03:00:00Z",
            }
        ]
    }
    other_head = {
        "sessions": [
            {**provenance, "git_head_start": "other", "started_utc": "2026-12-06T03:00:00Z"}
        ]
    }
    host_reasons = external15.arm_order_reasons(first, other_host)
    head_reasons = external15.arm_order_reasons(first, other_head)
    assert "p13 and p14 registered sessions do not share one host identity" in host_reasons
    assert "p13 and p14 registered sessions do not share one constant git HEAD" in head_reasons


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
