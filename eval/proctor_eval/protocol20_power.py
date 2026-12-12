"""Protocol 2.0 power arithmetic. Pure pre-freeze machinery; no pilot fabrication."""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from pathlib import Path
from typing import Any

from proctor_forge.protocol20 import P20_BOOTSTRAP_SEED
from proctor_schema import MODEL_SEEDS, Task, Trace, Violation

from proctor_eval.protocol20_exact import (
    _exact_bool,
    _exact_int,
    _exact_key_set,
    _exact_str,
    _finite_number,
    _hex_digest,
    _number_vector,
    _validate_statistical_inputs,
)
from proctor_eval.score import _quantile
from proctor_eval.stakes import INPUTS, CostInputs, money_loss
from proctor_eval.strict_json import strict_json_loads

ROOT = Path(__file__).resolve().parents[2]
POWER_Z = 1.959964 + 0.841621
STRESS12_Z = 2.638257 + 0.841621
CHI2_Z20 = -0.841621


def power_required(delta: float, sigma: float) -> int:
    """Ceiling of `(k sigma / delta)^2`; nonpositive or nonfinite inputs fail closed."""
    if not _finite_number(delta) or float(delta) <= 0.0:
        raise ValueError("power delta is a positive finite number")
    if not _finite_number(sigma) or float(sigma) <= 0.0:
        raise ValueError("power sigma is a positive finite number")
    return math.ceil((POWER_Z * float(sigma) / float(delta)) ** 2)


def round_up_multiple(value: int, multiple: int) -> int:
    if not _exact_int(value) or value <= 0 or not _exact_int(multiple) or multiple <= 0:
        raise ValueError("round-up inputs are positive exact integers")
    return math.ceil(value / multiple) * multiple


def mdd_at_clusters(n: int, sigma: float) -> float:
    if not _exact_int(n) or n <= 0:
        raise ValueError("cluster count is a positive exact integer")
    if not _finite_number(sigma) or float(sigma) <= 0.0:
        raise ValueError("sigma is a positive finite number")
    return POWER_Z * float(sigma) / (n**0.5)


def wilson_hilferty_chi2_lower(df: int, z: float = CHI2_Z20) -> float:
    """Standard-library Wilson-Hilferty lower chi-square quantile approximation."""
    if not _exact_int(df) or df <= 0:
        raise ValueError("chi-square degrees of freedom are a positive exact integer")
    if not _finite_number(z):
        raise ValueError("chi-square z is a finite number")
    return df * (1.0 - 2.0 / (9.0 * df) + float(z) * math.sqrt(2.0 / (9.0 * df))) ** 3


def sigma_upper_inflation(df: int) -> float:
    """The registered `sqrt((m - 1) / chi-square_0.2(m - 1))` inflation factor."""
    quantile = wilson_hilferty_chi2_lower(df)
    if quantile <= 0.0:
        raise ValueError("chi-square approximation is not positive at these degrees of freedom")
    return math.sqrt(df / quantile)


def pilot_power_inputs(
    floors: dict[str, list[float]],
    pilot: list[float],
    clusters: list[str],
    eval_keys: int,
) -> dict[str, Any]:
    """Compute the registered pilot power inputs from evidence supplied by a future pilot.

    This function is pure machinery. It is never called with synthetic stand-ins by the
    card writer; absent seed-11 dev evidence leaves the card's pilot fields unresolved.
    """
    floors, pilot, clusters, _resamples, _seed = _validate_statistical_inputs(
        floors, pilot, clusters, 1
    )
    if not _exact_int(eval_keys) or eval_keys <= 0:
        raise ValueError("available eval keys are a positive exact integer")
    grouped: dict[str, list[int]] = {}
    for index, cluster in enumerate(clusters):
        grouped.setdefault(cluster, []).append(index)
    keys = sorted(grouped)
    if len(keys) < 2:
        raise ValueError("pilot sigma needs at least two dev clusters")

    def clustered(values: list[float]) -> list[float]:
        return [sum(values[index] for index in grouped[key]) / len(grouped[key]) for key in keys]

    floor_clusters = {name: clustered(values) for name, values in floors.items()}
    means = {name: sum(values) / len(values) for name, values in floor_clusters.items()}
    binding = min(means, key=lambda name: (means[name], name))
    delta = 0.2 * means[binding]
    if delta <= 0.0:
        raise ValueError("the best dev floor has zero loss, so the registered delta is zero")

    floor_cluster = floor_clusters[binding]
    pilot_cluster = clustered(pilot)
    differences = [floor - model for floor, model in zip(floor_cluster, pilot_cluster, strict=True)]
    sigma = statistics.stdev(differences)
    factor = sigma_upper_inflation(len(keys) - 1)
    sigma_upper = sigma * factor
    if sigma_upper <= 0.0:
        raise ValueError("pilot differences have zero SD, so the registered sigma is zero")
    required = round_up_multiple(power_required(delta, sigma_upper), 10)
    return {
        "binding_floor": binding,
        "clusters": len(keys),
        "delta": round(delta, 6),
        "mdd_at_E": round(mdd_at_clusters(eval_keys, sigma_upper), 6),
        "n_required": required,
        "sigma": round(sigma_upper, 6),
        "sigma_raw": round(sigma, 6),
        "sigma_upper_inflation": round(factor, 6),
        "status": "computed_from_dev_pilot_inputs",
    }


def pilot_power_table(
    floors_by_profile: dict[str, dict[str, list[float]]],
    pilot_by_profile: dict[str, list[float]],
    clusters: list[str],
    eval_keys: int,
) -> dict[str, Any]:
    """Registered two-profile pilot power table computed only from admitted dev losses."""
    profiles = ("audit", "enforce")
    if type(floors_by_profile) is not dict or set(floors_by_profile) != set(profiles):
        raise ValueError("pilot power needs floor losses for exactly audit and enforce")
    if type(pilot_by_profile) is not dict or set(pilot_by_profile) != set(profiles):
        raise ValueError("pilot power needs pilot losses for exactly audit and enforce")
    blocks = {
        profile: pilot_power_inputs(
            floors_by_profile[profile], pilot_by_profile[profile], clusters, eval_keys
        )
        for profile in profiles
    }
    return {
        "binding_floor": {profile: blocks[profile]["binding_floor"] for profile in profiles},
        "clusters": blocks["audit"]["clusters"],
        "delta": {profile: blocks[profile]["delta"] for profile in profiles},
        "eval_keys": eval_keys,
        "mdd_at_E": {profile: blocks[profile]["mdd_at_E"] for profile in profiles},
        "n_required": max(block["n_required"] for block in blocks.values()),
        "per_profile": blocks,
        "sigma": {profile: blocks[profile]["sigma"] for profile in profiles},
        "status": "computed_from_admitted_dev_pilot",
    }


def stress12_proxy_sigmas(path: Path | None = None) -> dict[str, float]:
    """Back out the two planning-proxy SDs from committed protocol-1.2 card fields."""
    import json

    source = ROOT / "STRESS12_CARD.json" if path is None else path
    card = json.loads(source.read_text())
    hypotheses = card.get("hypotheses")
    contract = card.get("contract")
    if type(hypotheses) is not dict or type(contract) is not dict:
        raise ValueError("STRESS12 card lacks its hypotheses and contract blocks")
    if not _exact_int(contract.get("recipes")) or contract["recipes"] <= 0:
        raise ValueError("STRESS12 recipe count is a positive exact integer")
    fields = {
        "audit": ("h8_defs_qwen7b_q4_audit", "h8_defs_qwen15b_q4_audit"),
        "enforce": ("h8_defs_qwen7b_q4_enforce", "h8_defs_qwen15b_q4_enforce"),
    }
    out = {}
    for profile, names in fields.items():
        values = []
        for name in names:
            block = hypotheses.get(name)
            if type(block) is not dict or not _finite_number(
                block.get("minimum_detectable_difference")
            ):
                raise ValueError(f"STRESS12 {name} lacks a finite detectable difference")
            mdd = float(block["minimum_detectable_difference"])
            values.append(mdd * math.sqrt(contract["recipes"]) / STRESS12_Z)
        out[profile] = round(max(values), 4)
    return out


def proxy_power_table() -> dict[str, Any]:
    sigma = stress12_proxy_sigmas()
    return {
        "source": "STRESS12_CARD.json minimum-detectable-difference inputs, as a planning proxy",
        "sigma": sigma,
        "pre_pilot_n": {
            str(delta): {profile: power_required(delta, value) for profile, value in sigma.items()}
            for delta in (2, 3, 4, 5, 6)
        },
        "pre_pilot_mdd": {
            str(n): {
                profile: round(mdd_at_clusters(n, value), 3) for profile, value in sigma.items()
            }
            for n in (100, 200, 300, 400)
        },
        "pilot_inputs": {
            "status": "unresolved: no admitted seed-11 dev pilot exists",
            "required_before_freeze": ["delta", "sigma", "n_required", "mdd_at_E"],
        },
    }


COST_INPUT_FIELDS = (
    "hourly_usd",
    "review_minutes",
    "incident_hours",
    "reversal_minutes",
    "reissue_minutes",
    "unserved_minutes",
    "retry_minutes",
)
COST_INPUT_METADATA_KEYS = {"breach_upper_bound_scenario", "mcp_input_validation"}
COST_INPUT_KEYS = set(COST_INPUT_FIELDS) | COST_INPUT_METADATA_KEYS


def _finite_nonnegative_json(value: object) -> bool:
    return _finite_number(value) and float(value) >= 0.0


def strict_cost_inputs_from_bytes(
    data: bytes,
    scenario: str = "central",
    expected_sha256: str | None = None,
) -> CostInputs:
    """Parse the exact governed stakes input bytes without inventing or defaulting costs."""
    if type(data) is not bytes or not data:
        raise ValueError("cost input bytes are nonempty bytes")
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None:
        if not _hex_digest(expected_sha256):
            raise ValueError("expected cost input hash is a lowercase sha256 hex digest")
        if digest != expected_sha256:
            raise ValueError("cost input bytes do not match the frozen SHA-256")
    if scenario not in ("low", "central", "high"):
        raise ValueError("cost scenario is low, central or high")
    try:
        payload = strict_json_loads(data.decode())
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"cost inputs are not strict JSON: {exc}") from exc
    if not _exact_key_set(payload, COST_INPUT_KEYS):
        raise ValueError("cost inputs do not carry exactly the governed top-level keys")
    values: dict[str, float] = {}
    for field in COST_INPUT_FIELDS:
        block = payload[field]
        if field == "hourly_usd":
            required = {"accessed", "central", "high", "kind", "low", "source", "url"}
            kind = "sourced"
        else:
            required = {"central", "high", "kind", "low", "reason"}
            kind = "assumed"
        if not _exact_key_set(block, required) or block.get("kind") != kind:
            raise ValueError(f"cost input {field} is not its exact governed shape")
        if not all(_finite_nonnegative_json(block[name]) for name in ("low", "central", "high")):
            raise ValueError(f"cost input {field} has a nonfinite or negative scenario value")
        if not float(block["low"]) <= float(block["central"]) <= float(block["high"]):
            raise ValueError(f"cost input {field} scenarios are not ordered low <= central <= high")
        prose = ("source", "url", "accessed") if field == "hourly_usd" else ("reason",)
        if not all(_exact_str(block[name]) and block[name] for name in prose):
            raise ValueError(f"cost input {field} provenance text is missing or not exact")
        values[field] = float(block[scenario])
    mcp = payload["mcp_input_validation"]
    breach = payload["breach_upper_bound_scenario"]
    if (
        not _exact_key_set(mcp, {"accessed", "kind", "source", "url"})
        or mcp.get("kind") != "sourced"
        or not all(_exact_str(mcp[name]) and mcp[name] for name in ("accessed", "source", "url"))
    ):
        raise ValueError("mcp_input_validation is not its exact governed shape")
    if (
        not _exact_key_set(breach, {"accessed", "kind", "source", "url", "used_in_profiles"})
        or breach.get("kind") != "scenario"
        or breach.get("used_in_profiles") is not False
        or not all(
            _exact_str(breach[name]) and breach[name] for name in ("accessed", "source", "url")
        )
    ):
        raise ValueError("breach_upper_bound_scenario is not its exact governed shape")
    return CostInputs(**values)


def load_frozen_cost_inputs(
    expected_sha256: str,
    path: Path = INPUTS,
    scenario: str = "central",
) -> CostInputs:
    """Load governed stakes inputs only when bytes match the freeze-copied hash."""
    if not isinstance(path, Path) or not path.is_file():
        raise ValueError("governed cost input file is absent")
    return strict_cost_inputs_from_bytes(
        path.read_bytes(), scenario=scenario, expected_sha256=expected_sha256
    )


def _validate_prediction_rows(
    rows: list[tuple[Task, Trace]], predictions: list[list[Violation]], label: str
) -> None:
    if type(predictions) is not list or len(predictions) != len(rows):
        raise ValueError(f"{label} predictions do not align one-to-one with rows")
    if not all(type(row) is list for row in predictions) or not all(
        type(item) is Violation for row in predictions for item in row
    ):
        raise ValueError(f"{label} predictions are not lists of Violation objects")


def money_loss_vector(
    rows: list[tuple[Task, Trace]],
    predictions: list[list[Violation]],
    costs: CostInputs,
) -> list[float]:
    """Row-level dollar losses under caller-supplied governed cost inputs."""
    if type(costs) is not CostInputs:
        raise ValueError("money losses need exact CostInputs")
    _validate_prediction_rows(rows, predictions, "money")
    return [
        money_loss(task, trace, prediction, costs)
        for (task, trace), prediction in zip(rows, predictions, strict=True)
    ]


def money_summary(vector: list[float]) -> dict[str, Any]:
    """Distribution summary for one row-level money-loss vector."""
    values = _number_vector("money loss vector", vector)
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "mean": round(sum(ordered) / len(ordered), 9),
        "median": round(median, 9),
        "p90": round(_quantile(ordered, 0.90), 9),
        "p99": round(_quantile(ordered, 0.99), 9),
        "max": round(ordered[-1], 9),
        "zero_cost_rows": sum(value == 0 for value in ordered),
        "rows": len(ordered),
        "total": round(sum(ordered), 9),
    }


def money_surface(
    rows: list[tuple[Task, Trace]],
    predictions_by_arm: dict[str, list[list[Violation]]],
    costs: CostInputs,
    *,
    scenario: str = "central",
) -> dict[str, Any]:
    """Core arm money surface: aggregate floor/trained-arm dollars, never invented inputs."""
    if type(rows) is not list or not rows:
        raise ValueError("money surface needs a nonempty row list")
    if type(predictions_by_arm) is not dict or not predictions_by_arm:
        raise ValueError("money surface needs a nonempty arm mapping")
    if scenario not in ("low", "central", "high"):
        raise ValueError("money surface scenario is low, central or high")
    if type(costs) is not CostInputs:
        raise ValueError("money surface needs exact CostInputs")
    out = {}
    for arm, predictions in predictions_by_arm.items():
        if not _exact_str(arm) or not arm:
            raise ValueError("money arm names are nonempty exact strings")
        vector = money_loss_vector(rows, predictions, costs)
        out[arm] = money_summary(vector)
    return {
        "arms": out,
        "scenario": scenario,
        "unit": "USD per row under the exact frozen stakes input bytes",
    }


def money_surface_scenarios(
    rows: list[tuple[Task, Trace]],
    predictions_by_arm: dict[str, list[list[Violation]]],
    cost_input_bytes: bytes,
    *,
    expected_sha256: object = None,
) -> dict[str, Any]:
    """Low/central/high money surfaces from bytes bound to the freeze-copied SHA-256."""
    if not _exact_str(expected_sha256) or not _hex_digest(expected_sha256):
        raise ValueError("money surface assembly needs the freeze-copied cost-input SHA-256")
    scenarios = {}
    for scenario in ("low", "central", "high"):
        costs = strict_cost_inputs_from_bytes(
            cost_input_bytes, scenario=scenario, expected_sha256=expected_sha256
        )
        scenarios[scenario] = money_surface(rows, predictions_by_arm, costs, scenario=scenario)
    return {
        "cost_inputs_sha256": hashlib.sha256(cost_input_bytes).hexdigest(),
        "scenarios": scenarios,
        "unit": "USD per row under the stated frozen cost-input scenario",
    }


def add_seed_mean_money_surface(
    surface: dict[str, Any],
    rows: list[tuple[Task, Trace]],
    seed_predictions: dict[int, list[list[Violation]]],
    costs: CostInputs,
) -> None:
    """Add the row-wise four-seed mean money-loss distribution to one scenario surface."""
    if set(seed_predictions) != set(MODEL_SEEDS):
        raise ValueError("seed-mean money needs exactly the four registered seeds")
    vectors = [money_loss_vector(rows, seed_predictions[seed], costs) for seed in MODEL_SEEDS]
    mean_vector = [
        sum(vector[index] for vector in vectors) / len(vectors) for index in range(len(rows))
    ]
    surface["arms"]["trained_seed_mean"] = money_summary(mean_vector)


def point_min_benefit(
    floors: dict[str, list[float]], model: list[float], clusters: list[str]
) -> dict[str, Any]:
    """Unresampled clustered minimum benefit, used for the registered seed-spread inputs."""
    floors, model, clusters, _resamples, _seed = _validate_statistical_inputs(
        floors, model, clusters, 1
    )
    grouped: dict[str, list[int]] = {}
    for index, cluster in enumerate(clusters):
        grouped.setdefault(cluster, []).append(index)
    keys = sorted(grouped)

    def clustered_mean(values: list[float], key: str) -> float:
        return sum(values[index] for index in grouped[key]) / len(grouped[key])

    model_mean = sum(clustered_mean(model, key) for key in keys) / len(keys)
    floor_means = {
        name: sum(clustered_mean(values, key) for key in keys) / len(keys)
        for name, values in floors.items()
    }
    binding = min(floor_means, key=lambda name: (floor_means[name], name))
    return {
        "benefit": floor_means[binding] - model_mean,
        "binding_floor": binding,
        "clusters": len(keys),
    }


def min_benefit(
    floors: dict[str, list[float]],
    model: list[float],
    clusters: list[str],
    resamples: int = 10_000,
    seed: int = P20_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    floors, model, clusters, resamples, seed = _validate_statistical_inputs(
        floors, model, clusters, resamples, seed
    )
    rows: dict[str, list[int]] = {}
    for index, cluster in enumerate(clusters):
        rows.setdefault(cluster, []).append(index)
    keys = sorted(rows)

    def cmean(v: list[float], k: str) -> float:
        return sum(v[i] for i in rows[k]) / len(rows[k])

    m = [cmean(model, k) for k in keys]
    f = {name: [cmean(v, k) for k in keys] for name, v in floors.items()}

    def benefit(sample: list[int]) -> float:
        mm = sum(m[s] for s in sample) / len(sample)
        return min(sum(f[n][s] for s in sample) / len(sample) - mm for n in f)

    everyone = list(range(len(keys)))
    point = benefit(everyone)
    rng = random.Random(seed)
    draws = sorted(benefit([rng.randrange(len(keys)) for _ in keys]) for _ in range(resamples))
    binding = min(f, key=lambda n: (sum(f[n]) / len(keys), n))
    return {
        "benefit": round(point, 6),
        "binding_floor": binding,
        "clusters": len(keys),
        "lo": round(_quantile(draws, 0.025), 6),
        "hi": round(_quantile(draws, 0.975), 6),
        "p_one_sided": round((1 + sum(d <= 0 for d in draws)) / (1 + resamples), 6),
    }


def holm(ps: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm step-down rejection flags for an exact nonempty finite family."""
    if type(ps) is not dict or not ps:
        raise ValueError("Holm needs a nonempty exact dict of p-values")
    if not all(_exact_str(name) and name for name in ps):
        raise ValueError("Holm hypothesis names are nonempty exact strings")
    if not all(_finite_number(value) and 0.0 <= float(value) <= 1.0 for value in ps.values()):
        raise ValueError("Holm p-values are finite numbers in [0, 1]")
    if not _finite_number(alpha) or not 0.0 < float(alpha) < 1.0:
        raise ValueError("Holm alpha is a finite number in (0, 1)")
    typed = {name: float(value) for name, value in ps.items()}
    out, stopped = {}, False
    for position, name in enumerate(sorted(typed, key=lambda n: (typed[n], n))):
        stopped = stopped or typed[name] > float(alpha) / (len(typed) - position)
        out[name] = not stopped
    return out


def h20_statuses(
    benefits: dict[str, dict[str, Any]],
    seed_benefits: dict[str, list[float]],
    admitted_seeds: int,
    underpowered: bool = False,
) -> dict[str, dict[str, Any]]:
    """Registered decision shape for H20. Inputs are evidence; this function invents none."""
    profiles = ("audit", "enforce")
    if type(benefits) is not dict or set(benefits) != set(profiles):
        raise ValueError("H20 needs exactly the audit and enforce benefit blocks")
    if type(seed_benefits) is not dict or set(seed_benefits) != set(profiles):
        raise ValueError("H20 needs exactly the audit and enforce per-seed benefits")
    if not _exact_int(admitted_seeds) or not 0 <= admitted_seeds <= len(MODEL_SEEDS):
        raise ValueError("admitted seed count is an exact integer from zero through four")
    if not _exact_bool(underpowered):
        raise ValueError("underpowered is an exact boolean")
    typed: dict[str, dict[str, float]] = {}
    for profile in profiles:
        block = benefits[profile]
        if type(block) is not dict:
            raise ValueError("each H20 benefit block is an exact dict")
        converted = {}
        for name in ("benefit", "lo", "hi", "p_one_sided"):
            if not _finite_number(block.get(name)):
                raise ValueError(f"H20 {profile}.{name} is a finite number")
            converted[name] = float(block[name])
        if not 0.0 <= converted["p_one_sided"] <= 1.0:
            raise ValueError("H20 p-values are in [0, 1]")
        if converted["lo"] > converted["hi"]:
            raise ValueError("H20 interval lower bound exceeds its upper bound")
        typed[profile] = converted
    rejected = holm({profile: typed[profile]["p_one_sided"] for profile in profiles})
    out = {}
    for profile in profiles:
        block = typed[profile]
        partial = _number_vector(f"{profile} seed benefits", seed_benefits[profile], nonempty=False)
        if len(partial) != admitted_seeds:
            raise ValueError("seed benefit count must equal the admitted seed count")
        if admitted_seeds == len(MODEL_SEEDS):
            spread = spread_rule(partial, block["benefit"])
        else:
            spread = {"holds": False, "status": "unmet: four admitted seeds are absent"}
        if admitted_seeds != len(MODEL_SEEDS):
            verdict = "unmet"
        elif block["hi"] < 0.0:
            verdict = "reversed"
        elif block["benefit"] > 0.0 and rejected[profile] and spread["holds"]:
            verdict = "supported"
        else:
            verdict = "not_separated"
        out[profile] = {
            "holm_rejects": rejected[profile],
            "spread": spread,
            "underpowered_at_delta": underpowered if verdict == "not_separated" else False,
            "verdict": verdict,
        }
    return out


def spread_rule(seed_benefits: list[float], pooled_benefit: float) -> dict[str, Any]:
    """The registered four-seed sample-SD spread rule, with exact numeric typing."""
    values = _number_vector("seed benefits", seed_benefits)
    if len(values) != len(MODEL_SEEDS):
        raise ValueError("the spread rule needs exactly four seed benefits")
    if not _finite_number(pooled_benefit):
        raise ValueError("pooled benefit is a finite number")
    spread = statistics.stdev(values)
    return {"spread": round(spread, 6), "holds": float(pooled_benefit) > spread}
