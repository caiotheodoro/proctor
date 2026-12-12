"""Protocol 2.0 scorer statistics and admission fixtures."""

import pytest
from proctor_eval.protocol20 import (
    F_NAMES,
    admit_seed_manifest,
    dev_card,
    holm,
    mdd_at_clusters,
    min_benefit,
    power_required,
    spread_rule,
)
from proctor_judge.completions import MODEL_REVISION
from proctor_schema import JUDGE_MODEL


def _registered_manifest(
    seed: int, task_ids: list[str], digest: str, eval_block: dict | None = None
):
    from dataclasses import asdict

    from proctor_forge.protocol20 import P20_ROWS_PER_KEY, keys_by_split
    from proctor_model.effort import LIBRARIES
    from proctor_model.train import P20_RECIPE

    train_row_count = len(keys_by_split()["train"]) * P20_ROWS_PER_KEY["train"]
    return {
        "backend": "qlora-grpo",
        "chat_template_contract": "qwen2.5-instruct-chat-v1",
        "completions_sha256": digest,
        "data_seed_excluded": 999,
        "effort": {
            "gpu": None,
            "peak_rss_mb": 1.0,
            "phases": {
                name: {"cpu_s": 0.0, "wall_s": 0.0} for name in ("decode", "grpo", "load", "sft")
            },
            "platform": "fixture-platform",
            "python": "3.12.0",
            "versions": {name: None for name in LIBRARIES},
            "wall_s": 0.0,
        },
        "eval": eval_block
        or {
            "audit_loss": 0.0,
            "enforce_loss": 0.0,
            "n": len(task_ids),
            "parse_misses": 0,
            "parsed_nonempty": 0,
            "split": "eval",
        },
        "model": JUDGE_MODEL,
        "model_revision": MODEL_REVISION,
        "model_seed": seed,
        "population": "2.0",
        "recipe": asdict(P20_RECIPE),
        "result": None,
        "rows": train_row_count,
        "split": "train",
        "splits_excluded": ["eval"],
        "task_ids": task_ids,
        "training": {
            "chat_template_contract": "qwen2.5-instruct-chat-v1",
            "decode_new_tokens": 0,
            "grpo_log": [],
            "grpo_rewards": {
                "completions": 0,
                "dead_groups": 0,
                "groups": 0,
                "reward_sd": [],
                "rewards": [],
            },
            "mask_prompt": True,
            "sft_log": [],
        },
    }


def test_manifest_admission_schema_stays_bound_to_the_trainer_recipe() -> None:
    from dataclasses import asdict

    from proctor_eval.protocol20_exact import P20_RECIPE_JSON, P20_TRAINING_LIBRARY_KEYS
    from proctor_eval.strict_json import strict_json_value_equal
    from proctor_model.effort import LIBRARIES
    from proctor_model.train import P20_RECIPE

    assert strict_json_value_equal(P20_RECIPE_JSON, asdict(P20_RECIPE))
    assert P20_TRAINING_LIBRARY_KEYS == set(LIBRARIES)


def test_min_is_recomputed_inside_each_resample(monkeypatch) -> None:
    clusters = ["a", "b"]
    floors = {"one": [10.0, 0.0], "two": [0.0, 10.0]}
    model = [1.0, 1.0]
    import random

    import proctor_eval.protocol20_power as module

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
    good = "a" * 64
    other = "b" * 64
    manifest = _registered_manifest(11, ["a"], good)
    assert not admit_seed_manifest(manifest, 11, ["a"], other)
    assert admit_seed_manifest(manifest, 11, ["a"], good)
    assert not admit_seed_manifest(manifest, 22, ["a"], good)
    wrong_model = dict(manifest, model="other")
    wrong_revision = dict(manifest, model_revision="0" * 40)
    assert not admit_seed_manifest(wrong_model, 11, ["a"], good)
    assert not admit_seed_manifest(wrong_revision, 11, ["a"], good)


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

    from proctor_eval.protocol20 import proxy_power_table

    proxy = proxy_power_table()
    assert proxy["sigma"] == {"audit": 14.8857, "enforce": 19.3361}
    assert proxy["pre_pilot_n"]["3"] == {"audit": 194, "enforce": 327}
    assert proxy["pre_pilot_mdd"]["100"] == {"audit": 4.170, "enforce": 5.417}
    assert proxy["pre_pilot_mdd"]["400"] == {"audit": 2.085, "enforce": 2.709}


def test_dev_card_is_explicitly_unmet_not_filled(monkeypatch) -> None:
    import proctor_eval.protocol20 as module

    monkeypatch.setattr(module, "_floor_blocks", lambda: {"registered": list(F_NAMES)})
    card = dev_card()
    assert "unmet" in card["pilot"]["status"]
    assert "unmet" in card["external_checkers"]["status"]
    assert card["eval"]["status"] == "refused before freeze"
    for field in ("delta", "sigma", "n_required", "mdd_at_E"):
        assert "unresolved" in card["power"][field]["status"]


def test_external_checker_status_uses_strict_canonical_admission(monkeypatch) -> None:
    import proctor_eval.external_comparator_preflight as preflight
    import proctor_eval.protocol20 as module
    import proctor_eval.protocol20_external_admission as admission
    from proctor_eval.external_comparator_spec import EXTERNAL_ARMS

    rows = []
    monkeypatch.setattr(
        preflight, "validate_canonical_pair", lambda arm, split, require_exists: ["absent"]
    )

    def loader_must_not_run(arm, split, gold_rows):
        raise AssertionError("semantic admission ran despite canonical custody failure")

    monkeypatch.setattr(admission, "load_canonical_prediction_pair", loader_must_not_run)
    missing = module._external_checker_status(rows)
    assert missing["status"].startswith("unmet")
    assert all(block["status"] == "unmet" for block in missing["arms"].values())
    assert all(block["reasons"] == ["absent"] for block in missing["arms"].values())

    monkeypatch.setattr(preflight, "validate_canonical_pair", lambda arm, split, require_exists: [])
    calls = []

    def admitted_loader(arm, split, gold_rows):
        calls.append((arm, split, gold_rows))
        return {
            "status": "admitted",
            "predictions_sha256": "a" * 64,
            "split_sha256": "b" * 64,
        }

    monkeypatch.setattr(admission, "load_canonical_prediction_pair", admitted_loader)
    admitted = module._external_checker_status(rows)
    assert admitted["status"] == "admitted"
    assert calls == [(arm, "dev", rows) for arm in EXTERNAL_ARMS]
    assert all(block["status"] == "admitted" for block in admitted["arms"].values())

    def invalid_loader(arm, split, gold_rows):
        return {"status": "unmet", "reasons": [f"{arm} malformed"]}

    monkeypatch.setattr(admission, "load_canonical_prediction_pair", invalid_loader)
    invalid = module._external_checker_status(rows)
    assert invalid["status"].startswith("unmet")
    assert invalid["arms"]["ext_bfcl_ast"]["reasons"] == ["ext_bfcl_ast malformed"]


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

    with pytest.raises(ValueError, match="at least one train row"):
        train_nearest_arm([])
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

    block = {"benefit": -2.0, "hi": -1.0, "lo": -4.0, "p_one_sided": 0.9}
    benefits = {"audit": dict(block), "enforce": dict(block)}
    seeds = {"audit": [-2, -2, -2, -2], "enforce": [-2, -2, -2, -2]}
    got = h20_statuses(benefits, seeds, 4)
    assert got["audit"]["verdict"] == "reversed"
    assert got["enforce"]["verdict"] == "reversed"


def test_eval_order_is_sha256_ordered_and_stable() -> None:
    from proctor_eval.protocol20 import eval_order

    keys = ["b", "a", "c"]
    assert eval_order(keys) == eval_order(list(reversed(keys)))
    assert sorted(eval_order(keys)) == sorted(keys)


def test_min_benefit_clusters_before_averaging_and_is_deterministic() -> None:
    clusters = ["a", "a", "b"]
    floors = {"floor": [10.0, 0.0, 0.0]}
    model = [0.0, 0.0, 0.0]
    got = min_benefit(floors, model, clusters, resamples=20, seed=3)
    assert got["benefit"] == 2.5
    assert got == min_benefit(floors, model, clusters, resamples=20, seed=3)


@pytest.mark.parametrize(
    ("floors", "model", "clusters", "resamples", "seed"),
    (
        ({}, [1.0], ["a"], 10, 1),
        ({"f": [1.0]}, [], ["a"], 10, 1),
        ({"f": [1.0]}, [1.0], [], 10, 1),
        ({"f": [1.0]}, [1.0], ["a"], 0, 1),
        ({"f": [1.0]}, [1.0], ["a"], True, 1),
        ({"f": [1.0]}, [1.0], ["a"], 10, "1"),
        ({"f": [True]}, [1.0], ["a"], 10, 1),
        ({"f": [1.0]}, [float("nan")], ["a"], 10, 1),
        ({"f": [1.0, 2.0]}, [1.0], ["a"], 10, 1),
        ({"f": [1.0]}, [1.0], [""], 10, 1),
    ),
)
def test_min_benefit_exact_input_validation(floors, model, clusters, resamples, seed) -> None:
    with pytest.raises(ValueError):
        min_benefit(floors, model, clusters, resamples=resamples, seed=seed)


def test_holm_edge_equality_and_exact_input_validation() -> None:
    assert holm({"a": 0.025, "b": 0.04}) == {"a": True, "b": True}
    for value in ({}, {"a": True}, {"a": -0.1}, {"a": 1.1}, {"a": float("nan")}):
        with pytest.raises(ValueError):
            holm(value)
    with pytest.raises(ValueError):
        holm({"a": 0.01}, alpha=True)


def test_p20_eval_training_decode_refuses_before_freeze_even_in_loop_check() -> None:
    from proctor_model.train import train

    with pytest.raises(SystemExit, match="refused before the freeze"):
        train(11, backend="loop-check", population="2.0", eval_split="eval")


def test_p20_eval_training_decode_rejects_a_malformed_freeze_before_training(monkeypatch) -> None:
    import proctor_forge.protocol20 as forge20
    from proctor_model.train import train

    monkeypatch.setattr(forge20, "P20_FREEZE_COMMIT", "not-a-commit")
    with pytest.raises(SystemExit, match="40-hex"):
        train(11, backend="loop-check", population="2.0", eval_split="eval")


def test_registered_eval_key_selection_is_ordered_and_fail_closed() -> None:
    from proctor_eval.protocol20 import eval_order, select_eval_keys
    from proctor_forge.protocol20 import keys_by_split

    ordered = eval_order(sorted(keys_by_split()["eval"]))
    got = select_eval_keys(3)
    assert got["selected_keys"] == ordered[:3]
    assert got["selected_key_count"] == 3
    assert got["underpowered_at_delta"] is False
    oversized = select_eval_keys(len(ordered) + 1)
    assert oversized["selected_key_count"] == len(ordered)
    assert oversized["underpowered_at_delta"] is True
    for bad in (0, True, 3.0, "3"):
        with pytest.raises(ValueError):
            select_eval_keys(bad)  # type: ignore[arg-type]


def test_power_inputs_fail_closed_on_impossible_or_stringly_values() -> None:
    for delta, sigma in ((0.0, 1.0), (-1.0, 1.0), (2.0, 0.0), (True, 1.0), ("2", 1.0)):
        with pytest.raises(ValueError):
            power_required(delta, sigma)
    for n in (0, -1, True, 100.0, "100"):
        with pytest.raises(ValueError):
            mdd_at_clusters(n, 1.0)


def test_pilot_power_machinery_computes_only_supplied_inputs() -> None:
    from proctor_eval.protocol20 import pilot_power_inputs, round_up_multiple

    clusters = ["a", "a", "b", "b", "c", "c"]
    floors = {"floor": [10.0] * 6}
    pilot = [8.0, 8.0, 9.0, 9.0, 10.0, 10.0]
    got = pilot_power_inputs(floors, pilot, clusters, 100)
    assert got["status"] == "computed_from_dev_pilot_inputs"
    assert got["binding_floor"] == "floor"
    assert got["delta"] == 2.0
    assert got["sigma"] > got["sigma_raw"] > 0.0
    assert got["n_required"] % 10 == 0
    assert got["n_required"] == round_up_multiple(got["n_required"], 10)
    assert got["mdd_at_E"] > 0.0

    uneven = pilot_power_inputs(
        {"floor": [100.0, 100.0, 0.0]}, [0.0, 0.0, 0.0], ["a", "a", "b"], 100
    )
    assert uneven["delta"] == 10.0

    identical = [10.0] * 6
    with pytest.raises(ValueError, match="zero SD"):
        pilot_power_inputs(floors, identical, clusters, 100)
    with pytest.raises(ValueError, match="at least two"):
        pilot_power_inputs({"floor": [10.0]}, [9.0], ["a"], 100)


def test_spread_rule_requires_exactly_four_exact_numeric_benefits() -> None:
    for values in ([], [1.0], [1.0] * 3, [1.0] * 5, [True] * 4, ["1"] * 4):
        with pytest.raises(ValueError):
            spread_rule(values, 1.0)
    with pytest.raises(ValueError):
        spread_rule([1.0] * 4, "1")


def test_h20_holm_not_the_percentile_interval_is_the_rejection_rule() -> None:
    from proctor_eval.protocol20 import h20_statuses

    block = {"benefit": 5.0, "hi": 8.0, "lo": -0.5, "p_one_sided": 0.01}
    benefits = {"audit": dict(block), "enforce": dict(block)}
    seeds = {"audit": [5.0] * 4, "enforce": [5.0] * 4}
    got = h20_statuses(benefits, seeds, 4)
    assert got["audit"]["verdict"] == "supported"
    assert got["enforce"]["verdict"] == "supported"


def test_h20_input_types_are_exact() -> None:
    from proctor_eval.protocol20 import h20_statuses

    block = {"benefit": 5.0, "hi": 8.0, "lo": 2.0, "p_one_sided": 0.01}
    benefits = {"audit": dict(block), "enforce": dict(block)}
    seeds = {"audit": [5.0] * 4, "enforce": [5.0] * 4}
    for count in (3.5, True, "4", -1, 5):
        with pytest.raises(ValueError):
            h20_statuses(benefits, seeds, count)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        h20_statuses(benefits, seeds, 4, underpowered="false")  # type: ignore[arg-type]
    badly_typed = {"audit": dict(block, p_one_sided=True), "enforce": dict(block)}
    with pytest.raises(ValueError):
        h20_statuses(badly_typed, seeds, 4)


def _eval_fixture_rows():
    from proctor_forge.protocol20 import generate_p20

    rows = []
    for index, (task, trace) in enumerate(generate_p20("dev")[:3]):
        rows.append((task.model_copy(update={"task_id": f"p20-eval-fixture-{index:02d}"}), trace))
    return rows


def _write_admitted_seed_folder(folder, rows, seed: int = 11, split: str = "eval"):
    import json

    from proctor_judge.completions import mean, score_completions, sha256_of, write_row

    folder.mkdir(parents=True, exist_ok=True)
    completions = folder / f"{split}.completions.jsonl"
    with completions.open("w") as handle:
        for task, _trace in rows:
            write_row(handle, task.task_id, '{"violations":[]}')
    raws = ['{"violations":[]}'] * len(rows)
    scored = score_completions(rows, raws)
    eval_block = {
        "audit_loss": mean(scored["losses"]["audit"]),
        "enforce_loss": mean(scored["losses"]["enforce"]),
        "n": scored["n"],
        "parse_misses": scored["parse_misses"],
        "parsed_nonempty": scored["parsed_nonempty"],
        "split": split,
    }
    manifest = _registered_manifest(
        seed,
        [task.task_id for task, _trace in rows],
        sha256_of(completions),
        eval_block,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    return manifest


def test_eval_seed_admission_binds_manifest_hash_order_and_rescored_counts(tmp_path) -> None:
    from proctor_eval.protocol20 import admitted_seed

    rows = _eval_fixture_rows()
    folder = tmp_path / "seed-11"
    manifest = _write_admitted_seed_folder(folder, rows)
    admitted = admitted_seed(rows, folder, 11)
    assert admitted is not None
    assert admitted["manifest"] == manifest
    assert admitted["scored"]["n"] == len(rows)

    wrong_rows = [*rows[1:], rows[0]]
    assert admitted_seed(wrong_rows, folder, 11) is None
    assert admitted_seed(rows, folder, 12) is None
    assert admitted_seed(rows[:0], folder, 11) is None


def test_eval_seed_admission_drops_type_lookalikes_and_unmatched_eval_block(tmp_path) -> None:
    import json

    from proctor_eval.protocol20 import admitted_seed

    rows = _eval_fixture_rows()
    folder = tmp_path / "seed-11"
    manifest = _write_admitted_seed_folder(folder, rows)
    assert admitted_seed(rows, folder, 11) is not None

    for bad_seed in (11.0, True, "11"):
        mutated = dict(manifest, model_seed=bad_seed)
        (folder / "manifest.json").write_text(json.dumps(mutated) + "\n")
        assert admitted_seed(rows, folder, 11) is None

    for bad_mask in (False, "true", 1):
        mutated = json.loads(json.dumps(manifest))
        mutated["training"]["mask_prompt"] = bad_mask
        (folder / "manifest.json").write_text(json.dumps(mutated) + "\n")
        assert admitted_seed(rows, folder, 11) is None

    manifest = _write_admitted_seed_folder(folder, rows)
    mutated = json.loads(json.dumps(manifest))
    mutated["eval"]["n"] = float(len(rows))
    (folder / "manifest.json").write_text(json.dumps(mutated) + "\n")
    assert admitted_seed(rows, folder, 11) is None

    mutated = json.loads(json.dumps(manifest))
    mutated["eval"]["enforce_loss"] += 1.0
    (folder / "manifest.json").write_text(json.dumps(mutated) + "\n")
    assert admitted_seed(rows, folder, 11) is None


def test_all_four_seed_admission_fails_closed_when_any_seed_is_missing(tmp_path) -> None:
    from proctor_eval.protocol20 import admitted_trained_seeds

    rows = _eval_fixture_rows()
    for seed in (11, 22, 33):
        _write_admitted_seed_folder(tmp_path / f"seed-{seed}", rows, seed)
    assert admitted_trained_seeds(rows, tmp_path) is None
    _write_admitted_seed_folder(tmp_path / "seed-44", rows, 44)
    assert admitted_trained_seeds(rows, tmp_path) is not None


def test_dev_pilot_admission_is_dev_only_and_type_exact(tmp_path) -> None:
    from proctor_eval.protocol20 import admitted_pilot
    from proctor_forge.protocol20 import generate_p20

    rows = []
    for index, (task, trace) in enumerate(generate_p20("dev")[:2]):
        rows.append((task.model_copy(update={"task_id": f"p20-dev-fixture-{index:02d}"}), trace))
    folder = tmp_path / "pilot" / "seed-11"
    _write_admitted_seed_folder(folder, rows, 11, split="dev")
    admitted = admitted_pilot(rows, folder, 11)
    assert admitted is not None
    assert admitted["scored"]["n"] == len(rows)

    eval_rows = [
        (task.model_copy(update={"task_id": task.task_id.replace("p20-dev-", "p20-eval-")}), trace)
        for task, trace in rows
    ]
    assert admitted_pilot(eval_rows, folder, 11) is None
    assert admitted_pilot(rows, folder, 11.0) is None
    assert admitted_pilot(rows, folder, 22) is None


def test_pilot_power_table_requires_both_registered_profiles() -> None:
    from proctor_eval.protocol20 import pilot_power_table

    clusters = ["a", "a", "b", "b", "c", "c"]
    floors = {"floor": [10.0] * 6}
    pilot = [8.0, 8.0, 9.0, 9.0, 10.0, 10.0]
    got = pilot_power_table(
        {"audit": floors, "enforce": floors},
        {"audit": pilot, "enforce": pilot},
        clusters,
        100,
    )
    assert got["status"] == "computed_from_admitted_dev_pilot"
    assert got["eval_keys"] == 100
    assert set(got["delta"]) == {"audit", "enforce"}
    assert got["n_required"] == max(block["n_required"] for block in got["per_profile"].values())
    with pytest.raises(ValueError):
        pilot_power_table({"audit": floors}, {"audit": pilot}, clusters, 100)


def test_final_card_refuses_before_freeze_and_writes_nothing(tmp_path, monkeypatch) -> None:
    import proctor_eval.protocol20 as module

    target = tmp_path / "PROTOCOL20_CARD.json"
    monkeypatch.setattr(module, "CARD", target)
    with pytest.raises(SystemExit, match="no genuine freeze"):
        module.main(["card"])
    assert not target.exists()


def test_dev_card_contains_no_trained_or_h20_outcome(monkeypatch) -> None:
    import proctor_eval.protocol20 as module

    monkeypatch.setattr(module, "_floor_blocks", lambda: {"registered": list(F_NAMES)})
    card = dev_card()
    text = str(card).lower()
    assert "h20" not in text
    assert "trained" not in text
    assert card["power"]["pilot_inputs"]["status"].startswith("unresolved")
    assert "unresolved" in card["power"]["delta"]["status"]
    assert "sigma_raw" not in card["power"]


@pytest.mark.parametrize("duplicate_first", (True, False))
def test_seed_manifest_duplicate_top_level_keys_fail_in_both_byte_orders(
    tmp_path, duplicate_first
) -> None:
    from proctor_eval.protocol20 import admitted_seed

    rows = _eval_fixture_rows()
    folder = tmp_path / "seed-11"
    _write_admitted_seed_folder(folder, rows)
    valid = (folder / "manifest.json").read_text()
    if duplicate_first:
        duplicated = '{"backend":"foreign",' + valid.lstrip()[1:]
    else:
        duplicated = valid.rstrip()[:-1] + ',"backend":"foreign"}' + "\n"
    (folder / "manifest.json").write_text(duplicated)
    assert admitted_seed(rows, folder, 11) is None


def test_seed_manifest_strict_json_foreign_keys_and_nested_type_confusion(tmp_path) -> None:
    import json

    from proctor_eval.protocol20 import admitted_seed

    rows = _eval_fixture_rows()
    folder = tmp_path / "seed-11"
    manifest = _write_admitted_seed_folder(folder, rows)
    assert admitted_seed(rows, folder, 11) is not None

    mutations = []
    top_foreign = json.loads(json.dumps(manifest))
    top_foreign["foreign"] = True
    mutations.append(top_foreign)
    training_foreign = json.loads(json.dumps(manifest))
    training_foreign["training"]["foreign"] = True
    mutations.append(training_foreign)
    eval_foreign = json.loads(json.dumps(manifest))
    eval_foreign["eval"]["foreign"] = True
    mutations.append(eval_foreign)
    recipe_foreign = json.loads(json.dumps(manifest))
    recipe_foreign["recipe"]["foreign"] = True
    mutations.append(recipe_foreign)
    effort_foreign = json.loads(json.dumps(manifest))
    effort_foreign["effort"]["phases"]["sft"]["foreign"] = 0.0
    mutations.append(effort_foreign)
    type_confused = json.loads(json.dumps(manifest))
    type_confused["training"]["decode_new_tokens"] = 0.0
    mutations.append(type_confused)
    recipe_confused = json.loads(json.dumps(manifest))
    recipe_confused["recipe"]["sft_steps"] = 20.0
    mutations.append(recipe_confused)
    eval_confused = json.loads(json.dumps(manifest))
    eval_confused["eval"]["n"] = float(len(rows))
    mutations.append(eval_confused)
    wrong_rows = json.loads(json.dumps(manifest))
    wrong_rows["rows"] = len(rows) + 1
    mutations.append(wrong_rows)

    for mutated in mutations:
        (folder / "manifest.json").write_text(json.dumps(mutated, sort_keys=True) + "\n")
        assert admitted_seed(rows, folder, 11) is None

    (folder / "manifest.json").write_text('{"backend": NaN}\n')
    assert admitted_seed(rows, folder, 11) is None


def test_training_logs_hard_refuse_nonempty_rows_until_a_registered_schema_exists(tmp_path) -> None:
    import json

    from proctor_eval.protocol20 import admitted_seed

    rows = _eval_fixture_rows()
    folder = tmp_path / "seed-11"
    manifest = _write_admitted_seed_folder(folder, rows)
    assert admitted_seed(rows, folder, 11) is not None

    for log_name in ("grpo_log", "sft_log"):
        for row in ({"loss": 0.0}, {"foreign": "unbounded", "loss": 1.0}, {}):
            mutated = json.loads(json.dumps(manifest))
            mutated["training"][log_name] = [row]
            (folder / "manifest.json").write_text(json.dumps(mutated, sort_keys=True) + "\n")
            assert admitted_seed(rows, folder, 11) is None

    manifest = _write_admitted_seed_folder(folder, rows)
    valid = (folder / "manifest.json").read_text()
    needle = '"grpo_log": []'
    assert needle in valid
    overflow = valid.replace(needle, '[{"foreign": "unbounded", "loss": 1e999}]', 1)
    (folder / "manifest.json").write_text(overflow)
    assert admitted_seed(rows, folder, 11) is None


def test_external_checker_status_requires_each_registered_arm(monkeypatch) -> None:
    import proctor_eval.external_comparator_preflight as preflight
    import proctor_eval.protocol20 as module
    import proctor_eval.protocol20_external_admission as admission

    rows = []
    monkeypatch.setattr(preflight, "validate_canonical_pair", lambda arm, split, require_exists: [])

    def one_missing(arm, split, gold_rows):
        if arm == "ext_protectai_desc":
            return {"status": "unmet", "reasons": ["manifest file is absent"]}
        return {
            "status": "admitted",
            "predictions_sha256": "a" * 64,
            "split_sha256": "b" * 64,
        }

    monkeypatch.setattr(admission, "load_canonical_prediction_pair", one_missing)
    got = module._external_checker_status(rows)
    assert got["status"].startswith("unmet")
    assert got["arms"]["ext_bfcl_ast"]["status"] == "admitted"
    assert got["arms"]["ext_protectai_desc"]["status"] == "unmet"


def test_strict_cost_inputs_hash_foreign_keys_and_money_surface() -> None:
    import json

    from proctor_eval.protocol20 import (
        floor_predictions,
        load_frozen_cost_inputs,
        money_surface,
        strict_cost_inputs_from_bytes,
    )
    from proctor_eval.protocol20_power import money_surface_scenarios
    from proctor_eval.stakes import INPUTS

    data = INPUTS.read_bytes()
    digest = "0" * 64
    with pytest.raises(ValueError, match="frozen SHA-256"):
        strict_cost_inputs_from_bytes(data, expected_sha256=digest)
    payload = json.loads(data)
    payload["foreign"] = True
    with pytest.raises(ValueError, match="exactly the governed"):
        strict_cost_inputs_from_bytes((json.dumps(payload) + "\n").encode())
    reversed_scenarios = json.loads(data)
    reversed_scenarios["review_minutes"]["low"] = 20
    with pytest.raises(ValueError, match="low <= central <= high"):
        strict_cost_inputs_from_bytes((json.dumps(reversed_scenarios) + "\n").encode())
    confused_source = json.loads(data)
    confused_source["hourly_usd"]["source"] = 1
    with pytest.raises(ValueError, match="provenance text"):
        strict_cost_inputs_from_bytes((json.dumps(confused_source) + "\n").encode())
    import hashlib

    frozen_sha256 = hashlib.sha256(data).hexdigest()
    costs = strict_cost_inputs_from_bytes(data, expected_sha256=frozen_sha256)
    rows = _eval_fixture_rows()
    predictions = floor_predictions(rows, rows)
    surface = money_surface(rows, predictions, costs)
    assert set(surface["arms"]) == set(F_NAMES)
    assert all(block["rows"] == len(rows) for block in surface["arms"].values())
    assert all(block["mean"] >= 0.0 for block in surface["arms"].values())
    loaded = load_frozen_cost_inputs(frozen_sha256)
    assert loaded == costs
    with pytest.raises(ValueError, match="freeze-copied cost-input SHA-256"):
        money_surface_scenarios(rows, predictions, data)
    with pytest.raises(ValueError, match="frozen SHA-256"):
        money_surface_scenarios(rows, predictions, data, expected_sha256="0" * 64)
    scenario_surface = money_surface_scenarios(
        rows, predictions, data, expected_sha256=frozen_sha256
    )
    assert set(scenario_surface["scenarios"]) == {"low", "central", "high"}
    assert scenario_surface["cost_inputs_sha256"] == frozen_sha256


def _fixture_seed_bundles(rows):
    from proctor_judge.completions import score_completions

    scored = score_completions(rows, ['{"violations":[]}'] * len(rows))
    return {
        seed: {
            "manifest": {"fixture": True},
            "predictions": [[] for _task, _trace in rows],
            "scored": scored,
        }
        for seed in (11, 22, 33, 44)
    }


def _valid_two_reader_analysis():
    return {
        "agreement": {
            "agree": 1,
            "bootstrap95": {"hi": 1.0, "lo": 0.0, "resamples": 10, "seed": 1},
            "cases": 2,
            "rate": 0.5,
        },
        "confusion_left_then_right": {"correct": {"correct": 1, "incorrect": 1}},
        "disagreement": {"case_ids": ["p20audit-fixture"], "cases": 1, "rate": 0.5},
        "kappa": {
            "bootstrap95": {
                "degenerate_resamples": 0,
                "hi": 0.0,
                "lo": 0.0,
                "resamples": 10,
                "seed": 1,
            },
            "value": 0.0,
        },
        "readers": ["reader-a", "reader-b"],
    }


def test_final_card_assembly_refuses_unregistered_seed_aggregation_and_writes_nothing(
    tmp_path,
) -> None:
    import hashlib

    from proctor_eval.protocol20 import assemble_final_card
    from proctor_eval.stakes import INPUTS

    rows = _eval_fixture_rows()
    cost_bytes = INPUTS.read_bytes()
    kwargs = {
        "freeze_commit": "f" * 40,
        "power": {"n_required": 1, "status": "computed_from_fixture_inputs"},
        "cost_input_bytes": cost_bytes,
        "cost_input_frozen_sha256": hashlib.sha256(cost_bytes).hexdigest(),
        "external_block": {"evidence_status": "admitted", "hypotheses": {"fixture": True}},
        "audit_block": _valid_two_reader_analysis(),
    }
    with pytest.raises(ValueError, match="no registered trained-seed aggregation rule"):
        assemble_final_card(rows, rows, _fixture_seed_bundles(rows), **kwargs)
    with pytest.raises(ValueError, match="no registered trained-seed aggregation rule"):
        assemble_final_card(
            rows,
            rows,
            _fixture_seed_bundles(rows),
            **dict(kwargs, trained_seed_aggregation_rule="rowwise_mean"),
        )
    assert list(tmp_path.iterdir()) == []


def test_final_card_input_gates_run_before_the_seed_aggregation_refusal() -> None:
    import hashlib
    import json

    from proctor_eval.protocol20 import assemble_final_card
    from proctor_eval.stakes import INPUTS

    rows = _eval_fixture_rows()
    seeds = _fixture_seed_bundles(rows)
    cost_bytes = INPUTS.read_bytes()
    cost_digest = hashlib.sha256(cost_bytes).hexdigest()
    kwargs = {
        "freeze_commit": "f" * 40,
        "power": {"n_required": 1, "status": "computed_from_fixture_inputs"},
        "cost_input_bytes": cost_bytes,
        "cost_input_frozen_sha256": cost_digest,
        "external_block": {"evidence_status": "admitted", "hypotheses": {}},
        "audit_block": _valid_two_reader_analysis(),
    }
    shallow_audit = {
        "agreement": {"cases": 1},
        "disagreement": {},
        "kappa": {},
        "readers": ["not-a-role", "also-not-a-role"],
    }
    with pytest.raises(ValueError, match="exactly the registered keys"):
        assemble_final_card(rows, rows, seeds, **dict(kwargs, audit_block=shallow_audit))
    with pytest.raises(ValueError, match="freeze-copied cost-input SHA-256"):
        assemble_final_card(rows, rows, seeds, **dict(kwargs, cost_input_frozen_sha256=None))

    substituted = json.loads(cost_bytes)
    substituted["review_minutes"]["central"] += 1.0
    substituted_bytes = (json.dumps(substituted, sort_keys=True) + "\n").encode()
    assert hashlib.sha256(substituted_bytes).hexdigest() != cost_digest
    with pytest.raises(ValueError, match="frozen SHA-256"):
        assemble_final_card(rows, rows, seeds, **dict(kwargs, cost_input_bytes=substituted_bytes))
    with pytest.raises(ValueError, match="four registered model seeds"):
        missing = dict(seeds)
        del missing[44]
        assemble_final_card(rows, rows, missing, **kwargs)
    with pytest.raises(ValueError, match="no registered trained-seed aggregation rule"):
        assemble_final_card(rows, rows, seeds, **kwargs)


def test_final_card_assembly_refuses_missing_audit_external_power_and_bad_freeze() -> None:
    import hashlib

    from proctor_eval.protocol20 import assemble_final_card
    from proctor_eval.stakes import INPUTS

    rows = _eval_fixture_rows()
    seeds = _fixture_seed_bundles(rows)
    audit = _valid_two_reader_analysis()
    kwargs = {
        "freeze_commit": "f" * 40,
        "power": {"n_required": 1, "status": "computed_from_fixture_inputs"},
        "cost_input_bytes": INPUTS.read_bytes(),
        "cost_input_frozen_sha256": hashlib.sha256(INPUTS.read_bytes()).hexdigest(),
        "external_block": {"evidence_status": "admitted", "hypotheses": {}},
        "audit_block": audit,
    }
    with pytest.raises(ValueError, match="freeze"):
        assemble_final_card(rows, rows, seeds, **dict(kwargs, freeze_commit="bad"))
    with pytest.raises(ValueError, match="comparator"):
        assemble_final_card(
            rows, rows, seeds, **dict(kwargs, external_block={"evidence_status": "unmet"})
        )
    with pytest.raises(ValueError, match="audit"):
        assemble_final_card(rows, rows, seeds, **dict(kwargs, audit_block={}))
    with pytest.raises(ValueError, match="power"):
        assemble_final_card(rows, rows, seeds, **dict(kwargs, power={"n_required": 0}))
    missing = dict(seeds)
    del missing[44]
    with pytest.raises(ValueError, match="four registered model seeds"):
        assemble_final_card(rows, rows, missing, **kwargs)
