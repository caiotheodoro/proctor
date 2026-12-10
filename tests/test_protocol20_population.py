"""Protocol 2.0 pre-freeze population/envelope audit gates."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import proctor_eval.protocol20_population as audit_module
import pytest
from proctor_eval.protocol20_population import (
    DEEP_BLOCKS,
    FAST_BLOCKS,
    REGRESSION,
    _money_summary,
    max_jaccard_summary,
    registered_sft_batch_size,
)
from proctor_forge.protocol20 import generate_p20

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "PROTOCOL20_POPULATION_AUDIT.json"


@pytest.fixture(scope="module")
def scan() -> dict:
    return audit_module.fast_scan()


@pytest.fixture(scope="module")
def committed() -> dict:
    return json.loads(ARTIFACT.read_text())


def test_committed_fast_blocks_regenerate(committed: dict, scan: dict) -> None:
    for name in FAST_BLOCKS:
        assert committed[name] == scan[name]
    for name in DEEP_BLOCKS:
        assert name in committed


def test_regression_constants_match_the_committed_audit(committed: dict) -> None:
    assert audit_module.regression_mismatches(committed) == []


def test_exact_full_pairwise_jaccard_fixture() -> None:
    query = {frozenset({"a", "b"}), frozenset({"z"})}
    reference = {frozenset({"a", "b", "c"}), frozenset({"a", "d"})}
    got = max_jaccard_summary(query, reference)
    assert got["pairwise_comparisons"] == 4
    assert got["query_exact_match_count"] == 0
    assert got["min_query_maximum"]["exact"] == [0, 1]
    assert got["mean_query_maximum"]["exact"] == [1, 3]
    assert got["max_query_maximum"]["exact"] == [2, 3]
    assert got["mean_query_maximum"]["decimal"] == round(float(Fraction(1, 3)), 9)


def test_shape_key_disjointness_is_not_feature_space_disjointness(committed: dict) -> None:
    overlaps = committed["splits"]["shape_key_overlap_counts"]
    assert overlaps == {"train_dev": 0, "train_eval": 0, "dev_eval": 0}
    token_overlaps = committed["feature_duplication"]["exact_overlap_token_sets"]
    assert token_overlaps == REGRESSION["token_set_overlap"]
    assert all(count > 0 for count in token_overlaps.values())


def test_eval_boundary_removes_eval_rows_from_the_design_scan(committed: dict) -> None:
    boundary = committed["eval_boundary"]
    assert boundary["eval_rows_generated"] is False
    assert boundary["freeze_commit"] is None
    assert boundary["pilot"] == "unmet"
    assert boundary["external_checker"] == "unmet"
    assert boundary["population_resolution"] == "unmet"
    with pytest.raises(SystemExit, match="do not exist before the freeze"):
        generate_p20("eval")


def test_money_surface_is_framed_as_synthetic_design_evidence(committed: dict) -> None:
    money = committed["money_surface_dev"]
    assert "not realistic deployment cost evidence" in money["framing"]
    assert set(money["scenarios"]) == {"low", "central", "high"}
    central = money["scenarios"]["central"]
    assert central["flag_nothing"]["mean"] == REGRESSION["central_money_mean"]["flag_nothing"]
    assert central["flag_everything"]["mean"] == REGRESSION["central_money_mean"]["flag_everything"]
    assert central["flag_everything"]["mean"] < central["flag_nothing"]["mean"]


def test_money_summary_uses_the_registered_indexed_quantile_rule() -> None:
    got = _money_summary([100.0, 0.0, 2.0, 1.0])
    assert got["mean"] == 25.75
    assert got["median"] == 1.5
    assert got["p90"] == 2.0
    assert got["p99"] == 2.0
    assert got["max"] == 100.0
    assert got["zero_cost_rows"] == 1


def test_compute_envelope_is_arithmetic_from_the_split_counts(committed: dict) -> None:
    splits = committed["splits"]["splits"]
    envelope = committed["compute_envelope"]
    train_keys = splits["train"]["keys"]
    dev_rows = splits["dev"]["rows_implied"]
    eval_rows = splits["eval"]["rows_implied"]
    assert envelope["train_rows_materialized_before_training"] == splits["train"]["rows_implied"]
    assert envelope["train_rows_tokenized_before_training"] == splits["train"]["rows_implied"]
    assert envelope["completions"]["one_dev_pilot_rung"] == dev_rows
    assert envelope["completions"]["two_dev_pilot_rungs"] == dev_rows * 2
    assert envelope["completions"]["one_eval_seed"] == eval_rows
    assert envelope["completions"]["four_eval_seeds"] == eval_rows * 4
    counts = envelope["train_nearest_comparison_counts"]
    assert counts["dev_naive_rows"] == dev_rows * train_keys
    assert counts["dev_shape_key_cached"] == splits["dev"]["keys"] * train_keys
    assert counts["eval_naive_rows_per_seed"] == eval_rows * train_keys
    assert counts["eval_shape_key_cached_per_seed"] == splits["eval"]["keys"] * train_keys
    assert "not implemented" in envelope["train_nearest_acceleration"]
    assert envelope["status"].startswith("unmet:")


def test_sft_batch_size_is_the_static_trainer_literal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, committed: dict
) -> None:
    assert (
        committed["compute_envelope"]["sft_registered_recipe"]["per_device_train_batch_size"]
        == registered_sft_batch_size()
    )
    source = tmp_path / "train.py"
    source.write_text(
        "from transformers import TrainingArguments\n"
        "TrainingArguments(per_device_train_batch_size=7)\n"
    )
    monkeypatch.setattr(audit_module, "TRAIN_SOURCE", source)
    assert registered_sft_batch_size() == 7
    source.write_text(
        "from transformers import TrainingArguments\n"
        "batch = 7\n"
        "TrainingArguments(per_device_train_batch_size=batch)\n"
    )
    with pytest.raises(RuntimeError, match="not a static integer"):
        registered_sft_batch_size()


def test_fast_scan_never_generates_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(split: str) -> list:
        raise AssertionError(f"fast scan generated {split} rows")

    monkeypatch.setattr(audit_module, "generate_p20", forbidden)
    scan = audit_module.fast_scan()
    assert "dev_population_scan" not in scan
    assert "money_surface_dev" not in scan


def test_fast_check_fails_on_structural_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scan: dict, committed: dict
) -> None:
    drifted = json.loads(json.dumps(committed))
    drifted["lattice"]["plan_count"] += 1
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(drifted, indent=2, sort_keys=True) + "\n")
    monkeypatch.setattr(audit_module, "AUDIT", path)
    monkeypatch.setattr(audit_module, "fast_scan", lambda: scan)
    with pytest.raises(SystemExit, match="fast check failed"):
        audit_module.check_fast()


def test_fast_check_accepts_the_committed_artifact(
    monkeypatch: pytest.MonkeyPatch, scan: dict
) -> None:
    monkeypatch.setattr(audit_module, "fast_scan", lambda: scan)
    audit_module.check_fast()
