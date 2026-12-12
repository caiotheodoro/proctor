"""Protocol 2.0 power arithmetic. Pure pre-freeze machinery; no pilot fabrication."""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

from proctor_eval.protocol20_exact import (
    _exact_int,
    _finite_number,
    _validate_statistical_inputs,
)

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
