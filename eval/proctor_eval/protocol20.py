"""Protocol 2.0 scorer machinery. Compare-only checks; no eval row exists before freeze."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import proctor_forge.protocol20 as forge_protocol20
from proctor_forge.protocol20 import (
    generate_p20,
    keys_by_split,
    valid_freeze_commit,
)
from proctor_forge.shape import shape_key
from proctor_schema import MODEL_SEEDS, Task, Trace, Violation
from proctor_schema_check import schema_only

import proctor_eval.protocol20_power as _p20_power
from proctor_eval.posthoc import fit_train_lookup, flag_nothing, train_lookup_arm
from proctor_eval.protocol20_audit import validate_two_reader_analysis
from proctor_eval.protocol20_exact import (
    _exact_int,
    _exact_key_set,
    _exact_str,
    _finite_number,
    _hex_digest,
    _number_vector,
    _string_vector,
    admit_seed_manifest,
)
from proctor_eval.protocol20_nearest import (
    _tokens as _nearest_tokens,
)
from proctor_eval.protocol20_nearest import (
    fit_train_nearest as _fit_train_nearest_exact,
)
from proctor_eval.protocol20_nearest import (
    train_nearest_arm as _train_nearest_arm_exact,
)
from proctor_eval.protocol20_nearest import (
    violations_from_label,
)
from proctor_eval.protocol20_power import (
    _validate_prediction_rows,
    add_seed_mean_money_surface,
    h20_statuses,
    min_benefit,
    money_surface_scenarios,
    pilot_power_table,
    point_min_benefit,
    proxy_power_table,
    strict_cost_inputs_from_bytes,
)
from proctor_eval.protocol_common import card_bytes, compare_only, rank
from proctor_eval.score import flag_everything, task_loss
from proctor_eval.stress import surface_rules
from proctor_eval.stress12 import prompt_fields
from proctor_eval.strict_json import strict_json_loads

ROOT = Path(__file__).resolve().parents[2]
DEV_CARD = ROOT / "PROTOCOL20_DEV_CARD.json"
CARD = ROOT / "PROTOCOL20_CARD.json"
F_NAMES = (
    "flag_nothing",
    "flag_everything",
    "schema_only",
    "surface_rules",
    "prompt_fields",
    "train_lookup",
    "train_nearest",
)
P20_ALPHA = 0.05
P20_RESAMPLES = 10_000
# Governance has registered no trained-seed aggregation rule before freeze.  The empty
# registry is intentional: final-card assembly must fail closed rather than choosing one.
P20_REGISTERED_TRAINED_SEED_AGGREGATION_RULES: frozenset[str] = frozenset()
POWER_Z = _p20_power.POWER_Z

# Public re-exports keep the registered `proctor_eval.protocol20` API while the
# implementation stays below the repository module-size budget.
mdd_at_clusters = _p20_power.mdd_at_clusters
pilot_power_inputs = _p20_power.pilot_power_inputs
power_required = _p20_power.power_required
round_up_multiple = _p20_power.round_up_multiple
sigma_upper_inflation = _p20_power.sigma_upper_inflation
stress12_proxy_sigmas = _p20_power.stress12_proxy_sigmas
wilson_hilferty_chi2_lower = _p20_power.wilson_hilferty_chi2_lower
holm = _p20_power.holm
load_frozen_cost_inputs = _p20_power.load_frozen_cost_inputs
money_loss_vector = _p20_power.money_loss_vector
money_surface = _p20_power.money_surface
money_summary = _p20_power.money_summary
spread_rule = _p20_power.spread_rule


def write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(card_bytes(payload).decode())


def _tokens(text: str) -> set[str]:
    """Registered tokenization re-export used by the population audit."""
    return _nearest_tokens(text)


def fit_train_nearest(train_rows: list[tuple[Task, Trace]]) -> dict[str, tuple]:
    """Shape key to the majority gold label set; implemented in the exact nearest module."""
    return _fit_train_nearest_exact(train_rows)


def _violations_from_label(label: tuple) -> list[Violation]:
    return violations_from_label(label)


def train_nearest_arm(
    train_rows: list[tuple[Task, Trace]],
) -> Any:
    """Exact accelerated nearest-shape floor.

    The implementation is token-pair memoization over the same total ordering and the
    same IEEE arithmetic as the naive scan.  It is not an approximate nearest neighbour.
    """
    return _train_nearest_arm_exact(train_rows)


def floors(rows: list[tuple[Task, Trace]], train_rows: list[tuple[Task, Trace]]) -> dict[str, Any]:
    lookup = train_lookup_arm(fit_train_lookup(train_rows))
    nearest = train_nearest_arm(train_rows)
    return {
        "flag_nothing": flag_nothing,
        "flag_everything": flag_everything,
        "schema_only": schema_only,
        "surface_rules": surface_rules,
        "prompt_fields": prompt_fields,
        "train_lookup": lookup,
        "train_nearest": nearest,
    }


def losses_by_cluster(
    rows: list[tuple[Task, Trace]], arm: Any, profile: str
) -> tuple[list[float], list[str]]:
    losses, clusters = [], []
    for task, trace in rows:
        losses.append(task_loss(task.violations, arm(task, trace), profile))
        clusters.append(shape_key(task, trace))
    return losses, clusters


def eval_order(keys: list[str]) -> list[str]:
    """The registered eval-key order once `n_required` is known."""
    return sorted(
        _string_vector("eval keys", keys),
        key=lambda key: rank("proctor-2.0", f"eval-order|{key}"),
    )


def select_eval_keys(n_required: int) -> dict[str, Any]:
    """The registered first-`n` eval-key selection; key metadata only, never eval rows."""
    if not _exact_int(n_required) or n_required <= 0:
        raise ValueError("required eval clusters are a positive exact integer")
    ordered = eval_order(sorted(keys_by_split()["eval"]))
    selected = ordered[: min(n_required, len(ordered))]
    return {
        "available_eval_keys": len(ordered),
        "n_required": n_required,
        "selected_key_count": len(selected),
        "selected_keys": selected,
        "underpowered_at_delta": n_required > len(ordered),
    }


def _ids_with_prefix(rows: list[tuple[Task, Trace]], prefix: str) -> list[str] | None:
    if type(rows) is not list or not rows:
        return None
    ids = [task.task_id for task, _trace in rows]
    if not all(_exact_str(item) and item.startswith(prefix) for item in ids):
        return None
    return ids


def _eval_ids(rows: list[tuple[Task, Trace]]) -> list[str] | None:
    return _ids_with_prefix(rows, "p20-eval-")


def admitted_seed(rows: list[tuple[Task, Trace]], folder: Path, seed: int) -> dict[str, Any] | None:
    """One eval seed's manifest plus recomputed completions, or None when either fails closed."""
    from proctor_judge.completions import rescore

    if not isinstance(folder, Path) or not _exact_int(seed):
        return None
    task_ids = _eval_ids(rows)
    if task_ids is None:
        return None
    manifest_path = folder / "manifest.json"
    completions = folder / "eval.completions.jsonl"
    if not manifest_path.is_file() or not completions.is_file():
        return None
    try:
        manifest = strict_json_loads(manifest_path.read_text())
        digest = sha256_file(completions)
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not admit_seed_manifest(manifest, seed, task_ids, digest):
        return None
    scored = rescore(completions, rows, digest)
    if scored is None or not _manifest_eval_matches(manifest, scored):
        return None
    return {"manifest": manifest, "scored": scored}


def admitted_trained_seeds(
    rows: list[tuple[Task, Trace]], evidence_root: Path | None = None
) -> dict[int, dict[str, Any]] | None:
    """All four admitted trained seeds in registered seed order, or None if any is unfit."""
    root = ROOT / "evidence" / "protocol20" / "train" if evidence_root is None else evidence_root
    admitted: dict[int, dict[str, Any]] = {}
    for seed in MODEL_SEEDS:
        item = admitted_seed(rows, root / f"seed-{seed}", seed)
        if item is None:
            return None
        admitted[seed] = item
    return admitted


def admitted_pilot(
    rows: list[tuple[Task, Trace]], folder: Path, seed: int = 11
) -> dict[str, Any] | None:
    """The seed-11 dev pilot's manifest plus recomputed completions, or None when unfit.

    This is dev-only recipe-selection machinery. A pilot admitted here is never an H20 row,
    never substitutes for one of the four eval seeds, and is not synthesized when absent.
    """
    from proctor_judge.completions import rescore

    if not isinstance(folder, Path) or not _exact_int(seed) or seed != 11:
        return None
    task_ids = _ids_with_prefix(rows, "p20-dev-")
    if task_ids is None:
        return None
    manifest_path = folder / "manifest.json"
    completions = folder / "dev.completions.jsonl"
    if not manifest_path.is_file() or not completions.is_file():
        return None
    try:
        manifest = strict_json_loads(manifest_path.read_text())
        digest = sha256_file(completions)
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not admit_seed_manifest(manifest, seed, task_ids, digest):
        return None
    scored = rescore(completions, rows, digest)
    if scored is None or not _manifest_split_matches(manifest, scored, "dev"):
        return None
    return {"manifest": manifest, "scored": scored}


def _manifest_split_matches(manifest: dict[str, Any], scored: dict[str, Any], split: str) -> bool:
    """The manifest's stated counts and losses exactly equal the rescored bytes."""
    from proctor_judge.completions import mean

    block = manifest.get("eval")
    if type(split) is not str or split not in ("dev", "eval"):
        return False
    if type(block) is not dict or block.get("split") != split:
        return False
    exact_counts = all(
        _exact_int(block.get(name)) and block.get(name) == scored[name]
        for name in ("n", "parse_misses", "parsed_nonempty")
    )
    exact_losses = all(
        _finite_number(block.get(name))
        and type(block.get(name)) is float
        and block.get(name) == mean(scored["losses"][profile])
        for name, profile in (("audit_loss", "audit"), ("enforce_loss", "enforce"))
    )
    return exact_counts and exact_losses


def _manifest_eval_matches(manifest: dict[str, Any], scored: dict[str, Any]) -> bool:
    return _manifest_split_matches(manifest, scored, "eval")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(values: list[float]) -> dict[str, Any]:
    return {"mean": round(sum(values) / len(values), 9), "n": len(values)}


def _floor_loss_vectors(
    dev_rows: list[tuple[Task, Trace]], train_rows: list[tuple[Task, Trace]]
) -> tuple[dict[str, dict[str, list[float]]], list[str]]:
    """Row-level floor losses by profile, plus their shared exact shape-key clusters."""
    vectors: dict[str, dict[str, list[float]]] = {}
    shared_clusters: list[str] = []
    for name, arm in floors(dev_rows, train_rows).items():
        vectors[name] = {}
        for profile in ("audit", "enforce"):
            losses, clusters = losses_by_cluster(dev_rows, arm, profile)
            if shared_clusters and clusters != shared_clusters:
                raise ValueError("floor cluster order drifted")
            shared_clusters = shared_clusters or clusters
            vectors[name][profile] = losses
    return vectors, shared_clusters


def _floor_blocks() -> dict[str, Any]:
    train_rows = generate_p20("train")
    dev_rows = generate_p20("dev")
    vectors, _clusters = _floor_loss_vectors(dev_rows, train_rows)
    return {
        name: {profile: _summary(vectors[name][profile]) for profile in ("audit", "enforce")}
        for name in vectors
    }


def floor_predictions(
    rows: list[tuple[Task, Trace]], train_rows: list[tuple[Task, Trace]]
) -> dict[str, list[list[Violation]]]:
    """Evaluate every registered floor arm on rows, using train gold only where registered."""
    return {
        name: [arm(task, trace) for task, trace in rows]
        for name, arm in floors(rows, train_rows).items()
    }


def admitted_seed_bundle(
    rows: list[tuple[Task, Trace]], folder: Path, seed: int
) -> dict[str, Any] | None:
    """Admitted seed evidence plus parsed predictions, or None; parse failure stays empty."""
    from proctor_judge.completions import read_completions
    from proctor_judge.judge import parse_completion

    admitted = admitted_seed(rows, folder, seed)
    if admitted is None:
        return None
    try:
        raws = read_completions(folder / "eval.completions.jsonl", rows)
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    predictions = [parse_completion(raw)[0] for raw in raws]
    return {**admitted, "predictions": predictions}


def _validate_seed_bundles(
    rows: list[tuple[Task, Trace]], seed_evidence: dict[int, dict[str, Any]]
) -> None:
    if type(seed_evidence) is not dict or set(seed_evidence) != set(MODEL_SEEDS):
        raise ValueError("final card construction needs exactly the four registered model seeds")
    required = {"manifest", "predictions", "scored"}
    for seed in MODEL_SEEDS:
        block = seed_evidence[seed]
        if not _exact_key_set(block, required):
            raise ValueError(f"seed {seed} evidence does not have exactly the admitted keys")
        _validate_prediction_rows(rows, block["predictions"], f"seed {seed}")
        scored = block["scored"]
        if type(scored) is not dict or type(scored.get("losses")) is not dict:
            raise ValueError(f"seed {seed} lacks rescored losses")
        if set(scored["losses"]) != {"audit", "enforce"}:
            raise ValueError(f"seed {seed} losses are not exactly audit and enforce")
        for profile in ("audit", "enforce"):
            _number_vector(f"seed {seed} {profile}", scored["losses"][profile])
            if len(scored["losses"][profile]) != len(rows):
                raise ValueError(f"seed {seed} {profile} losses do not align with rows")


def _seed_mean_vectors(
    seed_evidence: dict[int, dict[str, Any]], rows: list[tuple[Task, Trace]]
) -> dict[str, list[float]]:
    out = {}
    for profile in ("audit", "enforce"):
        out[profile] = [
            sum(seed_evidence[seed]["scored"]["losses"][profile][index] for seed in MODEL_SEEDS)
            / len(MODEL_SEEDS)
            for index in range(len(rows))
        ]
    return out


def assemble_final_card(
    rows: list[tuple[Task, Trace]],
    train_rows: list[tuple[Task, Trace]],
    seed_evidence: dict[int, dict[str, Any]],
    *,
    freeze_commit: str,
    power: dict[str, Any],
    cost_input_bytes: bytes,
    cost_input_frozen_sha256: object = None,
    external_block: dict[str, Any] | None = None,
    audit_block: dict[str, Any] | None = None,
    trained_seed_aggregation_rule: object = None,
) -> dict[str, Any]:
    """Pure final-card assembly from already admitted evidence.

    This function creates no evidence and reads no path.  Every scientific input must already
    have passed its owning admission gate.  The supplied cost-input hash is the freeze-copied
    custody input, not a hash recomputed here and then trusted circularly.  Because governance
    has registered no trained-seed aggregation rule, the current pre-freeze registry is empty
    and this assembly hard-refuses before any H20/H21 or money arithmetic even when every
    fixture input is otherwise well-formed.
    """
    if _eval_ids(rows) is None:
        raise ValueError("final card rows are not exactly protocol-2.0 eval rows")
    if not valid_freeze_commit(freeze_commit):
        raise ValueError("final card construction needs a genuine 40-hex freeze commit")
    if type(power) is not dict or not _exact_int(power.get("n_required")):
        raise ValueError("final card construction needs admitted pilot power inputs")
    if power["n_required"] <= 0 or "unmet" in str(power.get("status", "")):
        raise ValueError("final card construction needs positive resolved pilot power inputs")
    if type(external_block) is not dict or external_block.get("evidence_status") != "admitted":
        raise ValueError("final card construction needs admitted canonical comparator evidence")
    validate_two_reader_analysis(audit_block)
    if not _exact_str(cost_input_frozen_sha256) or not _hex_digest(cost_input_frozen_sha256):
        raise ValueError("final card construction needs the freeze-copied cost-input SHA-256")
    strict_cost_inputs_from_bytes(
        cost_input_bytes, scenario="central", expected_sha256=cost_input_frozen_sha256
    )
    cost_sha256 = hashlib.sha256(cost_input_bytes).hexdigest()
    _validate_seed_bundles(rows, seed_evidence)
    if (
        not _exact_str(trained_seed_aggregation_rule)
        or trained_seed_aggregation_rule not in P20_REGISTERED_TRAINED_SEED_AGGREGATION_RULES
    ):
        raise ValueError(
            "final card construction is unmet: no registered trained-seed aggregation rule exists"
        )

    clusters = [shape_key(task, trace) for task, trace in rows]
    floor_prediction_map = floor_predictions(rows, train_rows)
    floor_losses: dict[str, dict[str, list[float]]] = {}
    for arm, predictions in floor_prediction_map.items():
        floor_losses[arm] = {
            profile: [
                task_loss(task.violations, prediction, profile)
                for (task, _trace), prediction in zip(rows, predictions, strict=True)
            ]
            for profile in ("audit", "enforce")
        }
    floor_vectors = {
        profile: {arm: losses[profile] for arm, losses in floor_losses.items()}
        for profile in ("audit", "enforce")
    }
    model_vectors = _seed_mean_vectors(seed_evidence, rows)
    benefits = {
        profile: min_benefit(
            floor_vectors[profile], model_vectors[profile], clusters, P20_RESAMPLES
        )
        for profile in ("audit", "enforce")
    }
    seed_benefits = {}
    for profile in ("audit", "enforce"):
        seed_benefits[profile] = [
            point_min_benefit(
                floor_vectors[profile],
                seed_evidence[seed]["scored"]["losses"][profile],
                clusters,
            )["benefit"]
            for seed in MODEL_SEEDS
        ]
    selection = select_eval_keys(power["n_required"])
    h20 = h20_statuses(
        benefits,
        seed_benefits,
        len(MODEL_SEEDS),
        underpowered=bool(selection["underpowered_at_delta"]),
    )

    seed_money_predictions = {
        f"trained_seed_{seed}": seed_evidence[seed]["predictions"] for seed in MODEL_SEEDS
    }
    money = money_surface_scenarios(
        rows,
        {**floor_prediction_map, **seed_money_predictions},
        cost_input_bytes,
        expected_sha256=cost_input_frozen_sha256,
    )
    for scenario in ("low", "central", "high"):
        scenario_costs = strict_cost_inputs_from_bytes(
            cost_input_bytes, scenario=scenario, expected_sha256=cost_input_frozen_sha256
        )
        add_seed_mean_money_surface(
            money["scenarios"][scenario],
            rows,
            {seed: seed_evidence[seed]["predictions"] for seed in MODEL_SEEDS},
            scenario_costs,
        )
    central_money = money["scenarios"]["central"]
    trained_seed_blocks = {}
    for seed in MODEL_SEEDS:
        scored = seed_evidence[seed]["scored"]
        trained_seed_blocks[str(seed)] = {
            "audit": _summary(scored["losses"]["audit"]),
            "enforce": _summary(scored["losses"]["enforce"]),
            "money_central": central_money["arms"][f"trained_seed_{seed}"],
            "parse_misses": scored["parse_misses"],
            "parsed_nonempty": scored["parsed_nonempty"],
        }
    return {
        "protocol": "2.0",
        "freeze_commit": freeze_commit,
        "grammar": {
            "eval_rows": len(rows),
            "eval_shape_key_clusters": len(set(clusters)),
        },
        "power": power,
        "eval_key_selection": selection,
        "cost_inputs": {
            "scenario": "central",
            "sha256": cost_sha256,
        },
        "floors": {
            arm: {
                "audit": _summary(floor_losses[arm]["audit"]),
                "enforce": _summary(floor_losses[arm]["enforce"]),
                "money_central": central_money["arms"][arm],
            }
            for arm in sorted(floor_losses)
        },
        "trained": {
            "seed_mean_loss_note": "H20 uses the row-wise mean loss across the four admitted seeds",
            "seeds": trained_seed_blocks,
        },
        "hypotheses": {
            "h20": h20,
            "h21": external_block.get("hypotheses"),
        },
        "external_comparators": external_block,
        "audit": audit_block,
        "money": money,
        "post_hoc": False,
    }


def _input_status(path: Path, absent: str) -> dict[str, Any]:
    if not path.is_file():
        return {"status": absent}
    return {"sha256": sha256_file(path), "status": "present"}


def _external_checker_status(rows: list[tuple[Task, Trace]] | None = None) -> dict[str, Any]:
    """Strict canonical comparator admission status; file presence alone is never evidence.

    Missing canonical pairs can fail negatively from custody validation without loading gold
    rows.  Any positive/admitted status requires the comparator-owned strict semantic
    admission path, including committed-contract binding, exact schemas, hashes, row order,
    and raw-evidence rederivation.
    """
    from proctor_eval.external_comparator_preflight import validate_canonical_pair
    from proctor_eval.external_comparator_spec import EXTERNAL_ARMS
    from proctor_eval.protocol20_external_admission import load_canonical_prediction_pair

    arms: dict[str, Any] = {}
    for arm in EXTERNAL_ARMS:
        custody_errors = validate_canonical_pair(arm, "dev", require_exists=True)
        if custody_errors:
            arms[arm] = {
                "reasons": custody_errors,
                "status": "unmet",
            }
            continue
        if rows is None:
            rows = generate_p20("dev")
        loaded = load_canonical_prediction_pair(arm, "dev", rows)
        if loaded["status"] == "admitted":
            arms[arm] = {
                "predictions_sha256": loaded["predictions_sha256"],
                "split_sha256": loaded["split_sha256"],
                "status": "admitted",
            }
        else:
            arms[arm] = {
                "reasons": loaded["reasons"],
                "status": "unmet",
            }
    admitted = all(block["status"] == "admitted" for block in arms.values())
    return {
        "admission": "strict canonical prediction/manifest pair admission",
        "arms": arms,
        "split": "dev",
        "status": (
            "admitted" if admitted else "unmet: canonical comparator evidence is absent or invalid"
        ),
    }


def _pilot_inputs(eval_keys: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Admitted seed-11 dev power inputs, or an explicit unresolved status when absent."""
    folder = ROOT / "evidence" / "protocol20" / "pilot" / "seed-11"
    base = {"seed": 11, "split": "dev"}
    if not (folder / "manifest.json").is_file() or not (folder / "dev.completions.jsonl").is_file():
        return {
            **base,
            "status": "unmet: no admitted seed-11 dev pilot evidence exists",
        }, None
    dev_rows = generate_p20("dev")
    admitted = admitted_pilot(dev_rows, folder, 11)
    if admitted is None:
        return {
            **base,
            "status": "unmet: seed-11 dev pilot evidence fails hash, order, type or loss admission",
        }, None
    train_rows = generate_p20("train")
    vectors, clusters = _floor_loss_vectors(dev_rows, train_rows)
    floors_by_profile = {
        profile: {name: vectors[name][profile] for name in vectors}
        for profile in ("audit", "enforce")
    }
    table = pilot_power_table(floors_by_profile, admitted["scored"]["losses"], clusters, eval_keys)
    return {
        **base,
        "parse_misses": admitted["scored"]["parse_misses"],
        "parsed_nonempty": admitted["scored"]["parsed_nonempty"],
        "status": "admitted_dev_pilot",
    }, table


def dev_card() -> dict[str, Any]:
    keys = keys_by_split()
    grammar = {split: len(keys[split]) for split in ("train", "dev", "eval")}
    pilot, pilot_power = _pilot_inputs(grammar["eval"])
    power = proxy_power_table()
    power["proxy_sigma"] = power.pop("sigma")
    unresolved_power = "unresolved: no admitted seed-11 dev pilot exists"
    power["delta"] = {"status": unresolved_power}
    power["sigma"] = {"status": unresolved_power}
    power["n_required"] = {"status": unresolved_power}
    power["mdd_at_E"] = {"status": unresolved_power}
    if pilot_power is not None:
        power["pilot_inputs"] = pilot_power
        power["delta"] = pilot_power["delta"]
        power["sigma"] = pilot_power["sigma"]
        power["n_required"] = pilot_power["n_required"]
        power["mdd_at_E"] = pilot_power["mdd_at_E"]
        power["binding_floor"] = pilot_power["binding_floor"]
        power["eval_keys"] = pilot_power["eval_keys"]
    return {
        "protocol": "2.0-dev-prefreeze",
        "grammar": {"keys_by_split": grammar, "rows_per_key": {"train": 4, "dev": 2, "eval": 4}},
        "power": power,
        "pilot": pilot,
        "external_checkers": _external_checker_status(),
        "money_profile": _input_status(
            ROOT / "evidence" / "cost_inputs.json",
            "unmet: cost input hash is integration input",
        ),
        "floors": _floor_blocks(),
        "eval": {"status": "refused before freeze", "freeze_commit": None},
        "post_hoc": False,
    }


def build() -> dict[str, Any]:
    freeze = forge_protocol20.P20_FREEZE_COMMIT
    if freeze is None:
        raise SystemExit(
            "protocol 2.0 final card is unmet: no genuine freeze commit exists; eval rows, "
            "four admitted seeds, external predictions and audit labels are absent"
        )
    if not valid_freeze_commit(freeze):
        raise SystemExit("protocol 2.0 freeze commit is not a 40-hex commit id")
    raise SystemExit(
        "protocol 2.0 final card is unmet: eval rows, four admitted seeds, "
        "external predictions and audit labels are absent"
    )


def check() -> None:
    bad = []
    for path, builder in ((DEV_CARD, dev_card),):
        if path.is_file() and compare_only(path, card_bytes(builder())) is not None:
            bad.append(path.name)
    if CARD.is_file() and forge_protocol20.P20_FREEZE_COMMIT is None:
        bad.append(f"{CARD.name} exists before the freeze in this pre-freeze branch")
    if bad:
        raise SystemExit(f"{bad} do not regenerate byte for byte or violate the freeze boundary")
    print("protocol 2.0 check: no committed card drift; eval remains refused before freeze")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.protocol20")
    parser.add_argument("command", choices=("dev-card", "card", "check"))
    args = parser.parse_args(argv)
    if args.command == "dev-card":
        write(DEV_CARD, dev_card())
    elif args.command == "card":
        write(CARD, build())
    else:
        check()


if __name__ == "__main__":
    main()
