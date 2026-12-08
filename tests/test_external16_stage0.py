"""Protocol 1.6 stage 0: exact synthetic tests for integrity and census mechanics."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from proctor_forge import external16 as x
from proctor_forge.external16 import FILES, LICENSE_PIN

STEMS = ["gpt-4o-airline", "sonnet-35-new-airline"]


def specs(tasks: int = 1, trials: int = 1, stems: list[str] | None = None) -> dict:
    return {
        stem: {"domain": "airline", "tasks": range(tasks), "trials": range(trials)}
        for stem in (stems or STEMS)
    }


def valid_record(task_id: int = 0, trial: int = 0, reward: float = 1.0) -> dict:
    return {
        "task_id": task_id,
        "trial": trial,
        "reward": reward,
        "info": {"task": {"instruction": "do it", "actions": [{"name": "act"}]}},
        "traj": [
            {"role": "system", "content": "policy"},
            {"role": "user", "content": "please"},
            {
                "role": "assistant",
                "content": "working",
                "tool_calls": [{"function": {"name": "act", "arguments": "{}"}}],
            },
            {"role": "tool", "name": "act", "content": "{}"},
        ],
    }


def empty_files(spec: dict) -> dict[str, list]:
    return {stem: [] for stem in spec}


# --- asset integrity ----------------------------------------------------------------------


def test_git_blob_object_id_is_the_git_object_hash() -> None:
    assert x.git_blob_sha1(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert hashlib.sha1(b"blob 3\0abc").hexdigest() == x.git_blob_sha1(b"abc")


def test_canonical_json_is_sorted_compact_utf8_and_rejects_nan() -> None:
    assert x.canonical_bytes({"b": 1, "a": "é"}) == '{"a":"é","b":1}'.encode()
    with pytest.raises(ValueError):
        x.canonical_bytes(float("nan"))


def test_strict_json_array_rejects_nonstrict_constants_and_shape() -> None:
    assert x.strict_json_array(b"[]") == []
    for raw in (b"[NaN]", b"[Infinity]", b"[-Infinity]", b"{}", b"\xff"):
        with pytest.raises(x.AssetMismatch):
            x.strict_json_array(raw)


def test_verify_asset_bytes_checks_length_blob_and_recorded_sha256() -> None:
    pin = {"bytes": 3, "git_blob_sha1": x.git_blob_sha1(b"abc")}
    got = x.verify_asset_bytes(b"abc", pin)
    assert got["sha256"] == hashlib.sha256(b"abc").hexdigest()
    pin["sha256"] = got["sha256"]
    assert x.verify_asset_bytes(b"abc", pin) == got
    with pytest.raises(x.AssetMismatch):
        x.verify_asset_bytes(b"abcd", pin)
    with pytest.raises(x.AssetMismatch):
        x.verify_asset_bytes(b"abc", {**pin, "sha256": "0" * 64})


def test_committed_source_manifest_is_the_frozen_pin_plus_mechanical_sha256() -> None:
    path = Path(__file__).resolve().parents[1] / "evidence" / "external16" / "SOURCES.json"
    manifest = json.loads(path.read_text())
    assert manifest["protocol"] == x.PROTOCOL
    assert manifest["commit"] == x.COMMIT
    assert set(manifest["files"]) == set(FILES)
    assert x.validate_manifest_immutable_pins(manifest) is None
    for name, pin in FILES.items():
        got = manifest["files"][name]
        assert got["bytes"] == pin["bytes"]
        assert got["git_blob_sha1"] == pin["git_blob_sha1"]
        assert isinstance(got["sha256"], str) and len(got["sha256"]) == 64
        int(got["sha256"], 16)
    for key, value in LICENSE_PIN.items():
        assert manifest["license"][key] == value


def test_manifest_pin_validator_rejects_every_immutable_pin_substitution() -> None:
    path = Path(__file__).resolve().parents[1] / "evidence" / "external16" / "SOURCES.json"
    original = json.loads(path.read_text())
    name = "gpt-4o-airline.json"

    for mutate in (
        lambda m: m["files"][name].update(bytes=m["files"][name]["bytes"] - 1),
        lambda m: m["files"][name].update(git_blob_sha1="0" * 40),
        lambda m: m["license"].update(bytes=LICENSE_PIN["bytes"] - 1),
        lambda m: m["license"].update(git_blob_sha1="0" * 40),
        lambda m: m["license"].update(sha256="0" * 64),
    ):
        mutated = json.loads(json.dumps(original))
        mutate(mutated)
        assert x.validate_manifest_immutable_pins(mutated) is not None


def test_census_cli_rejects_synthetic_substituted_manifest_pins(tmp_path: Path) -> None:
    """Regression test for the round-1 substitution proof: reject before reading rows."""

    root = Path(__file__).resolve().parents[1]
    cache = tmp_path / "cache"
    cache.mkdir()
    synthetic = b"[]"
    synthetic_pin = {
        "bytes": len(synthetic),
        "git_blob_sha1": x.git_blob_sha1(synthetic),
        "sha256": hashlib.sha256(synthetic).hexdigest(),
    }
    manifest = {
        "protocol": x.PROTOCOL,
        "commit": x.COMMIT,
        "files": {name: dict(synthetic_pin) for name in FILES},
        "license": dict(LICENSE_PIN),
    }
    for name in FILES:
        (cache / name).write_bytes(synthetic)
    (cache / "LICENSE").write_bytes(b"not-the-license")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    out = tmp_path / "out.json"

    pythonpath = os.pathsep.join(
        str(root / part)
        for part in (
            "schema",
            "forge",
            "oracle",
            "eval",
            "baselines/schema_check",
            "baselines/judge",
            "model",
            "scripts",
        )
    )
    env = {**os.environ, "PYTHONPATH": pythonpath}
    run = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "external16_feasibility.py"),
            "--manifest",
            str(manifest_path),
            "--cache",
            str(cache),
            "--out",
            str(out),
        ],
        capture_output=True,
        env=env,
        text=True,
        check=False,
    )
    assert run.returncode == 2
    assert '"error": "manifest_pin_mismatch"' in run.stderr
    assert "file byte or git object pin differs" in run.stderr
    assert run.stdout == ""
    assert not out.exists()


# --- identifiers and structural rules -----------------------------------------------------


def test_frozen_file_specs_imply_the_1980_record_maximum() -> None:
    assert set(x.FILE_SPECS) == {
        "gpt-4o-airline",
        "gpt-4o-retail",
        "sonnet-35-new-airline",
        "sonnet-35-new-retail",
    }
    assert list(x.FILE_SPECS["gpt-4o-airline"]["tasks"]) == list(range(50))
    assert list(x.FILE_SPECS["gpt-4o-retail"]["tasks"]) == list(range(115))
    assert list(x.FILE_SPECS["gpt-4o-airline"]["trials"]) == list(range(4))
    assert list(x.FILE_SPECS["sonnet-35-new-retail"]["trials"]) == list(range(8))
    maximum = sum(len(s["tasks"]) * len(s["trials"]) for s in x.FILE_SPECS.values())
    assert maximum == 1980


def test_record_and_cluster_id_derivation_is_exact() -> None:
    assert x.record_id("gpt-4o-airline", 7, 2, 3) == "gpt-4o-airline|task=7|trial=2|ord=000003"
    assert x.cluster_id("gpt-4o-airline", 7) == "airline|task=007"
    assert x.cluster_id("sonnet-35-new-retail", 114) == "retail|task=114"
    with pytest.raises(x.AssetMismatch):
        x.cluster_id("other", 0)


def test_a_valid_synthetic_record_has_no_structural_exclusion() -> None:
    assert x.structural_exclusion_reasons(valid_record()) == []


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda r: r.update(task_id="0"), "task_id_not_integer"),
        (lambda r: r.update(trial=True), "trial_not_integer"),
        (lambda r: r.update(traj=[]), "traj_not_nonempty_array"),
        (lambda r: r.update(reward=1), "reward_not_exact_binary_float"),
        (lambda r: r.update(reward=0.5), "reward_not_exact_binary_float"),
        (lambda r: r["info"]["task"].update(instruction=None), "instruction_not_string"),
        (lambda r: r["info"]["task"].update(actions=[]), "actions_not_nonempty_list"),
        (lambda r: r["traj"][2].update(tool_calls=[]), "no_nonempty_assistant_tool_calls"),
        (lambda r: r["traj"][1].update(role="x"), "message_role_invalid"),
        (lambda r: r["traj"][2].update(tool_calls={}), "assistant_tool_calls_not_list"),
        (lambda r: r["traj"][1].update(content=3), "user_content_not_string_or_null"),
        (lambda r: r["traj"][2].update(content=[]), "assistant_content_not_string_or_null"),
    ],
)
def test_each_structural_rule_has_a_stable_reason(mutate, reason) -> None:
    record = valid_record()
    mutate(record)
    assert reason in x.structural_exclusion_reasons(record)


def test_system_message_position_and_count_are_exact() -> None:
    record = valid_record()
    record["traj"].insert(1, record["traj"].pop(0))
    reasons = x.structural_exclusion_reasons(record)
    assert "first_message_not_system" in reasons
    assert "system_message_not_first" in reasons

    record = valid_record()
    record["traj"].append({"role": "system", "content": "second"})
    reasons = x.structural_exclusion_reasons(record)
    assert "system_message_count_not_one" in reasons
    assert "system_message_not_first" in reasons


# --- census shape, missing combinations, duplicates ---------------------------------------


def test_census_rejects_wrong_file_set_and_out_of_range_integer_ids() -> None:
    spec = specs()
    with pytest.raises(x.AssetMismatch):
        x.census({"gpt-4o-airline": []}, spec)
    files = empty_files(spec)
    files["gpt-4o-airline"] = [valid_record(task_id=1)]
    with pytest.raises(x.AssetMismatch, match="task id"):
        x.census(files, spec)
    files["gpt-4o-airline"] = [valid_record(trial=1)]
    with pytest.raises(x.AssetMismatch, match="trial"):
        x.census(files, spec)


def test_repeated_task_trial_combination_in_one_file_is_asset_mismatch() -> None:
    spec = specs()
    files = empty_files(spec)
    files["gpt-4o-airline"] = [valid_record(reward=1.0), valid_record(reward=0.0)]
    with pytest.raises(x.AssetMismatch, match="repeated task/trial"):
        x.census(files, spec)


def test_missing_combinations_mean_structurally_absent_not_admitted() -> None:
    spec = specs(tasks=2, trials=1)
    files = empty_files(spec)
    present_but_excluded = valid_record(task_id=1, reward=2.0)
    files["gpt-4o-airline"] = [valid_record(task_id=0), present_but_excluded]
    result = x.census(files, spec)
    assert result.exclusions_total == 1
    assert result.missing_combinations == [
        {"file_stem": "sonnet-35-new-airline", "task_id": 0, "trial": 0},
        {"file_stem": "sonnet-35-new-airline", "task_id": 1, "trial": 0},
    ]


def test_exact_duplicate_keeps_lowest_record_id_in_sha256_order() -> None:
    spec = specs()
    files = empty_files(spec)
    duplicate = valid_record()
    files["gpt-4o-airline"] = [duplicate]
    files["sonnet-35-new-airline"] = [json.loads(json.dumps(duplicate))]
    result = x.census(files, spec)
    assert result.duplicates == 1
    assert len(result.admitted) == 1
    ids = [
        x.record_id("gpt-4o-airline", 0, 0, 0),
        x.record_id("sonnet-35-new-airline", 0, 0, 0),
    ]
    expected = min(ids, key=lambda rid: (x.sha256_text(rid), rid))
    assert result.admitted[0].record_id == expected

    changed = json.loads(json.dumps(duplicate))
    changed["info"]["task"]["instruction"] = "different"
    files["sonnet-35-new-airline"] = [changed]
    result = x.census(files, spec)
    assert result.duplicates == 0
    assert len(result.admitted) == 2


# --- grouping, pair eligibility, canonical pair construction, decode order ----------------


def test_pair_eligible_requires_both_labels_inside_one_file_stem_group() -> None:
    spec = specs(trials=2)
    files = empty_files(spec)
    files["gpt-4o-airline"] = [valid_record(trial=0, reward=1.0)]
    files["sonnet-35-new-airline"] = [valid_record(trial=0, reward=0.0)]
    result = x.census(files, spec)
    assert result.mixed_clusters == {"airline|task=000"}
    assert result.pair_eligible_clusters == set()

    files["gpt-4o-airline"].append(valid_record(trial=1, reward=0.0))
    result = x.census(files, spec)
    assert result.mixed_clusters == {"airline|task=000"}
    assert result.pair_eligible_clusters == {"airline|task=000"}


def clustered_files(task_count: int, trials: int = 2) -> tuple[dict, dict]:
    spec = specs(tasks=task_count, trials=trials)
    files = empty_files(spec)
    for task in range(task_count):
        files["gpt-4o-airline"].extend(
            [
                valid_record(task_id=task, trial=0, reward=1.0),
                valid_record(task_id=task, trial=1, reward=0.0),
            ]
        )
    return spec, files


def test_canonical_pair_uses_trial_difference_then_exact_pair_hash() -> None:
    spec = specs(trials=4, stems=["gpt-4o-airline"])
    files = {
        "gpt-4o-airline": [
            valid_record(trial=0, reward=1.0),
            valid_record(trial=3, reward=1.0),
            valid_record(trial=1, reward=0.0),
            valid_record(trial=2, reward=0.0),
        ]
    }
    # The rows occupy ordinals 0..3. Two candidates tie at the minimum trial difference of 1.
    ids = {
        (trial, label): x.record_id("gpt-4o-airline", 0, trial, ordinal)
        for ordinal, (trial, label) in enumerate([(0, 1.0), (3, 1.0), (1, 0.0), (2, 0.0)])
    }
    candidates = [
        x.sha256_text(x.pair_key(ids[(0, 1.0)], ids[(1, 0.0)])),
        x.sha256_text(x.pair_key(ids[(3, 1.0)], ids[(2, 0.0)])),
    ]
    result = x.census(files, spec)
    chosen = result.canonical_pairs["airline|task=000"]
    assert chosen["trial_difference"] == 1
    assert chosen["pair_sha256"] == min(candidates)
    assert chosen["pair_key"] == x.pair_key(chosen["pass_record_id"], chosen["fail_record_id"])


def test_counterbalance_cost_precedes_trial_difference_and_pair_hash() -> None:
    spec = specs(tasks=2, trials=3)
    files = empty_files(spec)
    clusters = [f"airline|task={task:03d}" for task in range(2)]
    first_cluster = x.pairselect_order(clusters)[0]
    first_task = int(first_cluster.rsplit("=", 1)[1])
    second_task = 1 - first_task
    second_cluster = f"airline|task={second_task:03d}"

    # The first pairselect cluster admits only a gpt pair. On the next cluster the sonnet
    # candidate has zero counterbalance cost, so it must win even though its trial gap is worse.
    files["gpt-4o-airline"].extend(
        [
            valid_record(task_id=first_task, trial=0, reward=1.0),
            valid_record(task_id=first_task, trial=1, reward=0.0),
            valid_record(task_id=second_task, trial=0, reward=1.0),
            valid_record(task_id=second_task, trial=1, reward=0.0),
        ]
    )
    sonnet_pass = valid_record(task_id=second_task, trial=0, reward=1.0)
    sonnet_pass["synthetic_copy"] = "sonnet-pass"
    sonnet_fail = valid_record(task_id=second_task, trial=2, reward=0.0)
    sonnet_fail["synthetic_copy"] = "sonnet-fail"
    files["sonnet-35-new-airline"].extend([sonnet_pass, sonnet_fail])
    result = x.census(files, spec)
    assert result.pairselect_clusters[0] == first_cluster
    chosen = result.canonical_pairs[second_cluster]
    assert chosen["family"] == "sonnet"
    assert chosen["file_stem"] == "sonnet-35-new-airline"
    assert chosen["trial_difference"] == 2
    assert chosen["cost"] == 0


def test_pairselect_and_decode_sampling_orders_are_population_wide_and_independent() -> None:
    spec, files = clustered_files(3)
    result = x.census(files, spec)
    eligible = {f"airline|task={task:03d}" for task in range(3)}
    assert result.pair_eligible_clusters == eligible
    assert set(result.canonical_pairs) == eligible
    assert result.pairselect_clusters == sorted(
        eligible,
        key=lambda c: hashlib.sha256(f"proctor-tau16-pairselect|{c}".encode()).hexdigest(),
    )
    assert result.decode_clusters == sorted(
        eligible,
        key=lambda c: hashlib.sha256(f"proctor-tau16-cluster|{c}".encode()).hexdigest(),
    )
    assert x.pairselect_key("airline|task=000") != x.decode_cluster_key("airline|task=000")
    assert len(x.decode_sample_clusters(eligible, 2)) == 2
    assert set(x.decode_sample_clusters(eligible, 2)) <= eligible
    assert x.presentation_key(ids := "record") == f"proctor-tau16-order|{ids}"
    ordered = sorted(
        ["b-record", "a-record"],
        key=lambda rid: hashlib.sha256(f"proctor-tau16-order|{rid}".encode()).hexdigest(),
    )
    assert x.presentation_order("b-record", "a-record") == ordered


# --- aggregate-only feasibility object ----------------------------------------------------


def test_feasibility_verdict_and_counts_are_terminal_stage_logic() -> None:
    spec, files = clustered_files(2)
    result = x.census(files, spec)
    feasible = x.feasibility_object(result, powered_sample=2)
    assert feasible["verdict"] == "FEASIBLE"
    assert feasible["status"] is None
    assert feasible["feasibility"]["proceeded"] is True
    insufficient = x.feasibility_object(result, powered_sample=3)
    assert insufficient["verdict"] == "INSUFFICIENT_MIXED_CLUSTERS"
    assert insufficient["status"] == "INSUFFICIENT_MIXED_CLUSTERS"
    assert insufficient["feasibility"]["proceeded"] is False
    assert feasible["feasibility"]["admitted_records"] == 4
    assert feasible["feasibility"]["clusters"] == 2
    assert feasible["feasibility"]["pair_eligible_clusters"] == 2
    assert feasible["census"]["mixed_clusters"] == 2
    assert feasible["census"]["coverage"]["missing_combinations"] == len(
        feasible["feasibility"]["missing_combinations"]
    )


def test_feasibility_object_is_aggregate_only_and_hashes_are_composite_digests() -> None:
    spec, files = clustered_files(2)
    result = x.census(files, spec)
    obj = x.feasibility_object(result, powered_sample=2)
    text = json.dumps(obj, sort_keys=True)
    assert "record_id" not in text
    assert "pass_record_id" not in text
    assert "fail_record_id" not in text
    assert "|ord=" not in text
    assert "reward" not in text
    assert "confusion" not in text
    for digest in obj["construction_hashes"].values():
        assert isinstance(digest, str) and len(digest) == 64
        int(digest, 16)
    assert obj["construction_hashes"] == result.aggregate_hashes()
    assert obj["feasibility"]["exclusion_reasons"] == []


def test_exclusion_reasons_are_counts_only_in_the_aggregate_object() -> None:
    spec = specs()
    files = empty_files(spec)
    files["gpt-4o-airline"] = [valid_record(reward=1)]
    result = x.census(files, spec)
    obj = x.feasibility_object(result, powered_sample=0)
    assert obj["feasibility"]["exclusion_reasons"] == [
        {"reason": "reward_not_exact_binary_float", "count": 1}
    ]
    assert obj["census"]["exclusions"] == {
        "total": 1,
        "reasons": {"reward_not_exact_binary_float": 1},
    }
