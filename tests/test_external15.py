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
            "python": "3",
            "system": "test",
        },
        "last_task_id": "t1",
        "model_file_sha256": external15.MODEL_FILE["file_sha256"],
        "niceness": 10,
        "peak_rss_mb": 1.0,
        "prompt_tokens": 3,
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
