"""The top-level console interface is explicit, additive and wheel-installable."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVIDER = ROOT / "examples" / "providers" / "no_findings.py"


def clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def run_cli(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "proctor_cli", *args],
        cwd=cwd or ROOT,
        env=clean_env(),
        capture_output=True,
        text=True,
        timeout=90,
    )


def test_version_and_lane_catalog_without_pythonpath(tmp_path: Path) -> None:
    version = run_cli(["--version"], cwd=tmp_path)
    assert version.returncode == 0, version.stderr
    assert version.stdout.strip() == "proctor 0.2.0"

    lanes = run_cli(["lanes"], cwd=tmp_path)
    assert lanes.returncode == 0, lanes.stderr
    payload = json.loads(lanes.stdout)
    assert payload["format"] == "proctor.lanes.v1"
    assert sorted(payload["lanes"]) == ["external13", "external14", "stress", "stress12"]
    assert "external15" in payload["not_exposed"]


def test_console_script_and_version_are_declared_in_pyproject() -> None:
    import tomllib

    from proctor_cli import CLI_VERSION

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["version"] == CLI_VERSION
    assert project["scripts"]["proctor"] == "proctor_cli.main:main"


def test_dump_provider_score_pipeline_writes_normalized_score_output(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.jsonl"
    result = run_cli(
        [
            "dump",
            "stress12",
            "--workspace",
            str(ROOT),
            "--output",
            str(prompts),
        ]
    )
    assert result.returncode == 0, result.stderr
    lines = prompts.read_text().splitlines()
    assert lines
    first = json.loads(lines[0])
    assert sorted(first) == ["messages", "task_id"]

    subset = tmp_path / "prompts-subset.jsonl"
    subset.write_text("".join(line + "\n" for line in lines[:2]))
    predictions = tmp_path / "predictions.jsonl"
    provider = subprocess.run(
        [
            sys.executable,
            str(PROVIDER),
            "--input",
            str(subset),
            "--output",
            str(predictions),
            "--prediction-format",
            "completion",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert provider.returncode == 0, provider.stderr
    prediction_rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    assert len(prediction_rows) == 2
    assert all(json.loads(row["completion"])["violations"] == [] for row in prediction_rows)
    assert all(
        set(json.loads(row["completion"]))
        == {
            "intent",
            "required_tool",
            "tools_called",
            "required_tool_called",
            "descriptions_changed",
            "calls",
            "violations",
        }
        for row in prediction_rows
    )

    scored = tmp_path / "score.json"
    result = run_cli(
        [
            "score",
            "stress12",
            "--workspace",
            str(ROOT),
            "--predictions",
            str(predictions),
            "--output",
            str(scored),
        ]
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(scored.read_text())
    assert payload["format"] == "proctor.score-result.v1"
    assert payload["lane"] == "stress12"
    assert payload["protocol"] == "1.2"
    assert payload["status"] == "descriptive self-report; not a registered measurement"
    assert payload["result"]["n"] == 2
    assert payload["result"]["parse_misses"] == 0


def test_score_rejects_a_symlinked_predictions_path(tmp_path: Path) -> None:
    target = tmp_path / "target.jsonl"
    target.write_text("")
    linked = tmp_path / "predictions.jsonl"
    linked.symlink_to(target)
    output = tmp_path / "score.json"
    result = run_cli(
        [
            "score",
            "stress12",
            "--workspace",
            str(ROOT),
            "--predictions",
            str(linked),
            "--output",
            str(output),
        ]
    )
    assert result.returncode != 0
    assert "predictions path is not a regular file" in result.stderr
    assert not output.exists()


def test_stress_full_population_pipeline_uses_completion_format(tmp_path: Path) -> None:
    prompts = tmp_path / "stress-prompts.jsonl"
    dump = run_cli(["dump", "stress", "--workspace", str(ROOT), "--output", str(prompts)])
    assert dump.returncode == 0, dump.stderr
    predictions = tmp_path / "stress-predictions.jsonl"
    provider = subprocess.run(
        [
            sys.executable,
            str(PROVIDER),
            "--input",
            str(prompts),
            "--output",
            str(predictions),
            "--prediction-format",
            "completion",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert provider.returncode == 0, provider.stderr
    scored = tmp_path / "stress-score.json"
    score = run_cli(
        [
            "score",
            "stress",
            "--workspace",
            str(ROOT),
            "--predictions",
            str(predictions),
            "--output",
            str(scored),
        ]
    )
    assert score.returncode == 0, score.stderr
    payload = json.loads(scored.read_text())
    assert payload["lane"] == "stress"
    assert payload["result"]["parse_misses"] == 0
    prediction_rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    assert all(json.loads(row["completion"]) == {"violations": []} for row in prediction_rows)


def test_external13_dump_uses_the_explicit_workspace_and_omits_labels(tmp_path: Path) -> None:
    output = tmp_path / "external13.jsonl"
    result = run_cli(
        [
            "dump",
            "external13",
            "--workspace",
            str(ROOT),
            "--output",
            str(output),
            "--sample",
        ]
    )
    assert result.returncode == 0, result.stderr
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows
    assert sorted(rows[0]) == ["call", "request", "task_id", "tools"]
    assert "label" not in rows[0]
    assert "generator" not in rows[0]

    subset = tmp_path / "external13-subset.jsonl"
    subset.write_text("".join(line + "\n" for line in output.read_text().splitlines()[:2]))
    predictions = tmp_path / "external13-predictions.jsonl"
    provider = subprocess.run(
        [
            sys.executable,
            str(PROVIDER),
            "--input",
            str(subset),
            "--output",
            str(predictions),
            "--prediction-format",
            "violations",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert provider.returncode == 0, provider.stderr
    scored = tmp_path / "external13-score.json"
    score = run_cli(
        [
            "score",
            "external13",
            "--workspace",
            str(ROOT),
            "--predictions",
            str(predictions),
            "--output",
            str(scored),
        ]
    )
    assert score.returncode == 0, score.stderr
    payload = json.loads(scored.read_text())
    assert payload["format"] == "proctor.score-result.v1"
    assert payload["lane"] == "external13"
    assert "submitted" in payload["result"]


def test_external14_blind_dump_writes_only_opaque_rows_and_a_private_map(tmp_path: Path) -> None:
    output = tmp_path / "external14-blind.jsonl"
    map_out = tmp_path / "external14-map.json"
    result = run_cli(
        [
            "dump",
            "external14",
            "--workspace",
            str(ROOT),
            "--output",
            str(output),
            "--blind",
            "--map-out",
            str(map_out),
        ]
    )
    assert result.returncode == 0, result.stderr
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows
    assert sorted(rows[0]) == ["call", "request", "task_id", "tools"]
    assert rows[0]["task_id"].startswith("blind-")
    assert "label" not in rows[0]
    assert "generator" not in rows[0]
    mapping = json.loads(map_out.read_text())
    assert mapping["format"]
    assert len(mapping["tasks"]) == len(rows)

    subset = tmp_path / "external14-subset.jsonl"
    subset.write_text("".join(line + "\n" for line in output.read_text().splitlines()[:2]))
    predictions = tmp_path / "external14-predictions.jsonl"
    provider = subprocess.run(
        [
            sys.executable,
            str(PROVIDER),
            "--input",
            str(subset),
            "--output",
            str(predictions),
            "--prediction-format",
            "violations",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert provider.returncode == 0, provider.stderr
    scored = tmp_path / "external14-score.json"
    score = run_cli(
        [
            "score",
            "external14",
            "--workspace",
            str(ROOT),
            "--predictions",
            str(predictions),
            "--output",
            str(scored),
            "--blind-map",
            str(map_out),
        ]
    )
    assert score.returncode == 0, score.stderr
    payload = json.loads(scored.read_text())
    assert payload["format"] == "proctor.score-result.v1"
    assert payload["lane"] == "external14"
    assert payload["result"]["submitted"]
    assert payload["result"]["pair_completeness"]["rows"] == 2

    inside = run_cli(
        [
            "dump",
            "external14",
            "--workspace",
            str(ROOT),
            "--output",
            str(tmp_path / "second.jsonl"),
            "--blind",
            "--map-out",
            str(ROOT / "map-inside-workspace.json"),
        ]
    )
    assert inside.returncode != 0
    assert "outside --workspace" in inside.stderr
    assert not (ROOT / "map-inside-workspace.json").exists()
    assert not (tmp_path / "second.jsonl").exists()


def test_external14_map_out_without_blind_is_rejected(tmp_path: Path) -> None:
    result = run_cli(
        [
            "dump",
            "external14",
            "--workspace",
            str(ROOT),
            "--output",
            str(tmp_path / "rows.jsonl"),
            "--map-out",
            str(tmp_path / "map.json"),
        ]
    )
    assert result.returncode != 0
    assert "meaningful only with --blind" in result.stderr
    assert not (tmp_path / "rows.jsonl").exists()
    assert not (tmp_path / "map.json").exists()


def test_workspace_must_be_a_proctor_checkout(tmp_path: Path) -> None:
    (tmp_path / "evidence").mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "not-proctor"\n')
    result = run_cli(
        [
            "dump",
            "stress12",
            "--workspace",
            str(tmp_path),
            "--output",
            str(tmp_path / "rows.jsonl"),
        ]
    )
    assert result.returncode != 0
    assert "not for the proctor project" in result.stderr
    assert not (tmp_path / "rows.jsonl").exists()


def test_missing_lane_evidence_is_a_structured_error_not_a_traceback(tmp_path: Path) -> None:
    (tmp_path / "evidence").mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "proctor"\n')
    result = run_cli(
        [
            "dump",
            "external13",
            "--workspace",
            str(tmp_path),
            "--output",
            str(tmp_path / "rows.jsonl"),
        ]
    )
    assert result.returncode != 0
    assert "proctor: dump failed:" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "rows.jsonl").exists()


def test_output_refuses_evidence_and_existing_file(tmp_path: Path) -> None:
    evidence_output = ROOT / "evidence" / "cli-should-never-write.jsonl"
    result = run_cli(
        [
            "dump",
            "stress12",
            "--workspace",
            str(ROOT),
            "--output",
            str(evidence_output),
        ]
    )
    assert result.returncode != 0
    assert "workspace/evidence" in result.stderr
    assert not evidence_output.exists()

    output = tmp_path / "rows.jsonl"
    output.write_text("already here\n")
    result = run_cli(["dump", "stress12", "--workspace", str(ROOT), "--output", str(output)])
    assert result.returncode != 0
    assert "output exists" in result.stderr
    assert output.read_text() == "already here\n"


def test_lane_specific_options_are_rejected_on_the_wrong_lane(tmp_path: Path) -> None:
    result = run_cli(
        [
            "dump",
            "stress12",
            "--workspace",
            str(ROOT),
            "--output",
            str(tmp_path / "rows.jsonl"),
            "--sample",
        ]
    )
    assert result.returncode != 0
    assert "do not apply" in result.stderr


def test_provider_rejects_duplicate_task_ids(tmp_path: Path) -> None:
    dump = tmp_path / "dump.jsonl"
    dump.write_text(
        json.dumps({"task_id": "same", "messages": []})
        + "\n"
        + json.dumps({"task_id": "same", "messages": []})
        + "\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(PROVIDER),
            "--input",
            str(dump),
            "--output",
            str(tmp_path / "predictions.jsonl"),
            "--prediction-format",
            "completion",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "duplicate task_id" in result.stderr
