"""The h4/judge clone-regeneration ledger is explicit and byte-reproducible."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from proctor_eval import reproducibility

ROOT = Path(__file__).resolve().parents[1]


def test_ledger_regenerates_and_is_clone_negative() -> None:
    path = ROOT / "REPRODUCIBILITY_LEDGER.json"
    payload = json.loads(path.read_text())
    historical = payload["historical_model_evidence"]
    assert payload["schema"] == "proctor.reproducibility-ledger.v1"
    assert historical["clone_regenerable"] is False
    assert historical["cannot_regenerate"] == ["h4", "judge"]
    assert historical["can_regenerate_unrelated_model_free_blocks"] == [
        "flag_everything",
        "schema_only",
        "h1",
        "h2",
        "h3",
        "results.post_hoc",
    ]
    assert (
        historical["card_sha256"]
        == hashlib.sha256((ROOT / "MEASUREMENT_CARD.json").read_bytes()).hexdigest()
    )
    assert path.read_bytes() == reproducibility.canonical(reproducibility.payload())
    assert reproducibility.check() == []


def test_ledger_names_every_exact_missing_h4_and_judge_input() -> None:
    payload = json.loads((ROOT / "REPRODUCIBILITY_LEDGER.json").read_text())
    rows = payload["historical_model_evidence"]["missing_inputs"]
    by_path = {row["path"]: row for row in rows}
    expected = {
        "artifacts/judge/test.json",
        "artifacts/judge/test.completions.jsonl",
    }
    for seed in (11, 22, 33, 44):
        expected.add(f"artifacts/train/seed-{seed}/manifest.json")
        expected.add(f"artifacts/train/seed-{seed}/test.completions.jsonl")
    assert set(by_path) == expected
    assert len(rows) == len(expected)
    assert by_path["artifacts/judge/test.json"]["status"] == "absent_from_publication"
    assert by_path["artifacts/judge/test.completions.jsonl"]["status"] == "never_retained"
    for seed in (11, 22, 33, 44):
        assert by_path[f"artifacts/train/seed-{seed}/manifest.json"]["status"] == (
            "absent_from_publication"
        )
        assert by_path[f"artifacts/train/seed-{seed}/test.completions.jsonl"]["status"] == (
            "never_retained"
        )


def test_release_mismatch_is_disclosed_without_a_release_decision() -> None:
    payload = json.loads((ROOT / "REPRODUCIBILITY_LEDGER.json").read_text())
    release = payload["release_status"]
    assert release["package_version"] == "0.2.0"
    assert release["latest_historical_git_tag"] == "v0.1.0"
    assert release["version_matches_latest_historical_tag"] is False
    assert release["status"] == "mismatch_disclosed"
    assert release["action_taken"] == "none"
    assert "owner" in release["boundary"]


def test_reproducibility_check_cli_passes() -> None:
    got = subprocess.run(
        [sys.executable, "-m", "proctor_eval.reproducibility", "check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert got.returncode == 0, got.stderr
    assert "ledger regenerates" in got.stdout


def test_writer_is_deterministic_in_a_copy(tmp_path) -> None:
    for name in ("pyproject.toml", "MEASUREMENT_CARD.json"):
        shutil.copy2(ROOT / name, tmp_path / name)
    first = reproducibility.write(tmp_path).read_bytes()
    second = reproducibility.write(tmp_path).read_bytes()
    assert first == second == reproducibility.canonical(reproducibility.payload(tmp_path))
