"""Protocol 2.0 scorer statistics and admission fixtures."""

import pytest
from proctor_eval.protocol20 import (
    F_NAMES,
    admit_seed_manifest,
    dev_card,
    holm,
    min_benefit,
    power_required,
    spread_rule,
)
from proctor_judge.completions import MODEL_REVISION
from proctor_schema import JUDGE_MODEL


def test_min_is_recomputed_inside_each_resample(monkeypatch) -> None:
    clusters = ["a", "b"]
    floors = {"one": [10.0, 0.0], "two": [0.0, 10.0]}
    model = [1.0, 1.0]
    import random

    import proctor_eval.protocol20 as module

    original_quantile = module._quantile
    captured = []

    def capture(draws, q):
        captured.append(list(draws))
        return original_quantile(draws, q)

    monkeypatch.setattr(module, "_quantile", capture)
    got = min_benefit(floors, model, clusters, resamples=100, seed=1)
    assert got["benefit"] == 4.0
    assert -1.0 <= got["lo"] <= got["hi"] <= 4.0

    # A fixed winner would score floor "one" in every resample. In all-"b" resamples the
    # correct inside-the-loop minimum switches candidates in single-cluster resamples.
    rng = random.Random(1)
    fixed_one = []
    for _ in range(100):
        sample = [rng.randrange(2) for _ in range(2)]
        fixed_one.append(sum(floors["one"][s] for s in sample) / 2 - 1.0)
    assert captured[0] != sorted(fixed_one)


def test_holm_steps_down() -> None:
    assert holm({"a": 0.01, "b": 0.04}) == {"a": True, "b": True}
    assert holm({"a": 0.03, "b": 0.04}) == {"a": False, "b": False}


def test_hash_mismatch_drops_the_seed() -> None:
    manifest = {
        "backend": "qlora-grpo",
        "population": "2.0",
        "model": JUDGE_MODEL,
        "model_revision": MODEL_REVISION,
        "model_seed": 11,
        "chat_template_contract": "qwen2.5-instruct-chat-v1",
        "completions_sha256": "abc",
        "task_ids": ["a"],
    }
    assert not admit_seed_manifest(manifest, 11, ["a"], "def")
    manifest["completions_sha256"] = "def"
    assert admit_seed_manifest(manifest, 11, ["a"], "def")
    assert not admit_seed_manifest(manifest, 22, ["a"], "def")
    wrong_model = dict(manifest, model="other")
    wrong_revision = dict(manifest, model_revision="0" * 40)
    assert not admit_seed_manifest(wrong_model, 11, ["a"], "def")
    assert not admit_seed_manifest(wrong_revision, 11, ["a"], "def")


def test_spread_rule_blocks_a_wide_seed_spread() -> None:
    got = spread_rule([12.0, -2.0, 12.0, -2.0], 5.0)
    assert round(got["spread"], 2) == 8.08
    assert got["holds"] is False


def test_definition_rules_is_not_a_floor() -> None:
    assert "definition_rules" not in F_NAMES
    assert "oracle_ceiling" not in F_NAMES


def test_power_arithmetic_matches_registered_prepilot_table() -> None:
    assert power_required(2, 14.8857) == 435
    assert power_required(2, 19.3361) == 734
    assert power_required(5, 14.8857) == 70
    assert power_required(5, 19.3361) == 118


def test_dev_card_is_explicitly_unmet_not_filled(monkeypatch) -> None:
    import proctor_eval.protocol20 as module

    monkeypatch.setattr(module, "_floor_blocks", lambda: {"registered": list(F_NAMES)})
    card = dev_card()
    assert "unmet" in card["pilot"]["status"]
    assert "unmet" in card["external_checkers"]["status"]
    assert card["eval"]["status"] == "refused before freeze"
    with pytest.raises(KeyError):
        _ = card["power"]["delta"]


def test_external_checker_status_binds_only_split_specific_manifests(tmp_path, monkeypatch) -> None:
    import proctor_eval.protocol20 as module

    folder = tmp_path / "evidence" / "protocol20" / "external_checker" / "ext_bfcl_ast"
    folder.mkdir(parents=True)
    monkeypatch.setattr(module, "ROOT", tmp_path)

    (folder / "manifest.json").write_text("{}\n")
    legacy = module._external_checker_status()
    assert "unmet" in legacy["status"]

    (folder / "dev.manifest.json").write_text("{}\n")
    bound = module._external_checker_status()
    assert bound["status"] == "present"
    assert bound["manifests"] == 1

    (folder / "eval.manifest.json").write_text("{}\n")
    both = module._external_checker_status()
    assert both["status"] == "present"
    assert both["manifests"] == 2


def test_unparseable_completion_is_empty() -> None:
    from proctor_judge.judge import parse_completion

    assert parse_completion("garbage") == ([], True)


def test_dev_card_bytes_are_deterministic(monkeypatch) -> None:
    import proctor_eval.protocol20 as module
    from proctor_eval.protocol20 import card_bytes

    monkeypatch.setattr(module, "_floor_blocks", lambda: {"registered": list(F_NAMES)})
    assert card_bytes(dev_card()) == card_bytes(dev_card())


def test_train_nearest_returns_the_exact_key_gold() -> None:
    from proctor_eval.protocol20 import train_nearest_arm
    from proctor_forge.protocol20 import generate_p20

    rows = generate_p20("dev")[:2]
    predict = train_nearest_arm(rows)
    task, trace = rows[0]
    from proctor_forge.shape import shape_key

    key = shape_key(task, trace)
    possible = [
        other.violations for other, other_trace in rows if shape_key(other, other_trace) == key
    ]
    assert any(predict(task, trace) == violations for violations in possible)


def test_proxy_mdd_table_matches_registered_arithmetic() -> None:
    from proctor_eval.protocol20 import mdd_at_clusters

    assert round(mdd_at_clusters(100, 14.8857), 3) == 4.170
    assert round(mdd_at_clusters(400, 19.3361), 3) == 2.709


def test_h20_missing_seed_is_unmet_not_not_separated() -> None:
    from proctor_eval.protocol20 import h20_statuses

    benefits = {
        "audit": {"benefit": 5.0, "hi": 8.0, "lo": 2.0, "p_one_sided": 0.01},
        "enforce": {"benefit": 5.0, "hi": 8.0, "lo": 2.0, "p_one_sided": 0.01},
    }
    got = h20_statuses(benefits, {"audit": [5, 5, 5], "enforce": [5, 5, 5]}, 3)
    assert got["audit"]["verdict"] == "unmet"
    assert got["enforce"]["verdict"] == "unmet"


def test_h20_reversed_interval_is_reversed() -> None:
    from proctor_eval.protocol20 import h20_statuses

    benefits = {"audit": {"benefit": -2.0, "hi": -1.0, "lo": -4.0, "p_one_sided": 0.9}}
    got = h20_statuses(benefits, {"audit": [-2, -2, -2, -2]}, 4)
    assert got["audit"]["verdict"] == "reversed"


def test_eval_order_is_sha256_ordered_and_stable() -> None:
    from proctor_eval.protocol20 import eval_order

    keys = ["b", "a", "c"]
    assert eval_order(keys) == eval_order(list(reversed(keys)))
    assert sorted(eval_order(keys)) == sorted(keys)
