"""REAL-0 power and compute stop arithmetic.

These functions are planning gates.  They produce operational stop decisions, not
scientific power or performance evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import variance

Z_ALPHA_002 = 2.326348
Z_POWER_090 = 1.281552
POWER_MULTIPLIER = (Z_ALPHA_002 + Z_POWER_090) ** 2
DEFAULT_VARIANCE_INFLATION = 1.25


@dataclass(frozen=True)
class PowerDecision:
    required_sessions: int | None
    status: str
    variance_upper: float | None
    reason: str


def required_session_count(variance_upper: float, minimum_important_difference: float) -> int:
    if variance_upper < 0 or not math.isfinite(variance_upper):
        raise ValueError("variance upper input must be finite and nonnegative")
    if minimum_important_difference <= 0 or not math.isfinite(minimum_important_difference):
        raise ValueError("minimum important difference must be positive and finite")
    return math.ceil(POWER_MULTIPLIER * variance_upper / (minimum_important_difference**2))


def power_gate(
    development_differences: list[float],
    minimum_important_difference: float,
    cap_sessions: int = 280,
    minimum_sessions: int = 100,
    minimum_nonconstant: int = 30,
    variance_inflation: float = DEFAULT_VARIANCE_INFLATION,
) -> PowerDecision:
    """Apply the registered-shaped underpowered stop to session-level differences."""

    if len(development_differences) < minimum_sessions:
        return PowerDecision(None, "INFEASIBLE_UNDERPOWERED", None, "too few development sessions")
    nonconstant = sum(1 for value in development_differences if value != 0)
    if nonconstant < minimum_nonconstant:
        return PowerDecision(
            None, "INFEASIBLE_UNDERPOWERED", None, "too few nonconstant development sessions"
        )
    if variance_inflation < 1 or not math.isfinite(variance_inflation):
        raise ValueError("variance inflation must be finite and at least one")
    sample_variance = variance(development_differences)
    upper = sample_variance * variance_inflation
    required = required_session_count(upper, minimum_important_difference)
    if required > cap_sessions:
        return PowerDecision(
            required, "INFEASIBLE_UNDERPOWERED", upper, "required sessions exceed cap"
        )
    return PowerDecision(required, "POWER_GATE_PASS", upper, "within cap")


@dataclass(frozen=True)
class ComputeDecision:
    projected_cpu_hours: float
    cap_cpu_hours: float
    status: str
    reason: str


def compute_gate(projected_cpu_hours: float, cap_cpu_hours: float = 240.0) -> ComputeDecision:
    if projected_cpu_hours < 0 or not math.isfinite(projected_cpu_hours):
        raise ValueError("projected CPU-hours must be finite and nonnegative")
    if cap_cpu_hours <= 0 or not math.isfinite(cap_cpu_hours):
        raise ValueError("CPU-hour cap must be positive and finite")
    if projected_cpu_hours > cap_cpu_hours:
        return ComputeDecision(
            projected_cpu_hours,
            cap_cpu_hours,
            "INFEASIBLE_COMPUTE",
            "projection exceeds hard cap",
        )
    return ComputeDecision(projected_cpu_hours, cap_cpu_hours, "COMPUTE_GATE_PASS", "within cap")


def synthetic_power_fixture() -> list[float]:
    """Deterministic 120-session arithmetic fixture used only to exercise the gate."""

    values = []
    for index in range(120):
        if index < 90:
            values.append(-1.0 + (index % 5) * 0.1)
        else:
            values.append(0.0)
    # Mean centering is unnecessary for a variance screen; exact values are deterministic.
    return values


def fixture_cpu_projection(
    input_count: int, mean_prompt_tokens: float, mean_completion_tokens: float
) -> float:
    """Transparent arithmetic projection for injected fixtures, not a throughput measurement."""

    if input_count < 0 or mean_prompt_tokens < 0 or mean_completion_tokens < 0:
        raise ValueError("projection inputs must be nonnegative")
    assumed_tokens_per_cpu_second = 2.0
    total_tokens = input_count * (mean_prompt_tokens + mean_completion_tokens)
    return total_tokens / assumed_tokens_per_cpu_second / 3600.0
