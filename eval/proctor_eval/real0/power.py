"""REAL-0 power and compute stop arithmetic.

These functions are planning gates.  They produce operational stop decisions, not
scientific power or performance evidence.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from statistics import variance

Z_ALPHA_002 = 2.326348
Z_POWER_090 = 1.281552
POWER_MULTIPLIER = (Z_ALPHA_002 + Z_POWER_090) ** 2
DEFAULT_VARIANCE_INFLATION = 1.25
# The floor is an operational guard, not a statistically derived constant: this
# rehearsal treats fewer than 30 required sessions as too little information for
# a readiness plan even when the simplified variance arithmetic produces less.
MINIMUM_REQUIRED_SESSIONS = 30


@dataclass(frozen=True)
class PowerDecision:
    required_sessions: int | None
    status: str
    variance_upper: float | None
    reason: str
    distinct_difference_count: int | None = None
    off_modal_difference_count: int | None = None
    minimum_required_sessions: int = MINIMUM_REQUIRED_SESSIONS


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
    minimum_distinct_values: int = 2,
    minimum_off_modal_sessions: int = 30,
    minimum_required_sessions: int = MINIMUM_REQUIRED_SESSIONS,
    variance_inflation: float = DEFAULT_VARIANCE_INFLATION,
) -> PowerDecision:
    """Apply the registered-shaped underpowered stop to session-level differences.

    The variability screen is genuinely nonconstant and nondegenerate for this
    rehearsal: the series must contain at least ``minimum_distinct_values``
    distinct finite differences and at least ``minimum_off_modal_sessions``
    observations differing from the modal value.  Passing those screens is not
    enough to pass the gate; the resulting requirement is bounded below by a
    deliberately conservative operational floor of 30 sessions.
    """

    if minimum_distinct_values < 2:
        raise ValueError("minimum distinct-value screen must require at least two values")
    if minimum_off_modal_sessions < 1:
        raise ValueError("minimum off-modal session screen must be positive")
    if minimum_required_sessions < 1:
        raise ValueError("minimum required-session floor must be positive")
    if any(not math.isfinite(value) for value in development_differences):
        raise ValueError("development differences must be finite")
    if len(development_differences) < minimum_sessions:
        return PowerDecision(None, "INFEASIBLE_UNDERPOWERED", None, "too few development sessions")
    value_counts = Counter(development_differences)
    distinct_count = len(value_counts)
    modal_count = max(value_counts.values())
    off_modal_count = len(development_differences) - modal_count
    if distinct_count < minimum_distinct_values:
        return PowerDecision(
            None,
            "INFEASIBLE_UNDERPOWERED",
            None,
            "development differences are constant or too degenerate",
            distinct_difference_count=distinct_count,
            off_modal_difference_count=off_modal_count,
            minimum_required_sessions=minimum_required_sessions,
        )
    if off_modal_count < minimum_off_modal_sessions:
        return PowerDecision(
            None,
            "INFEASIBLE_UNDERPOWERED",
            None,
            "too few off-modal development sessions",
            distinct_difference_count=distinct_count,
            off_modal_difference_count=off_modal_count,
            minimum_required_sessions=minimum_required_sessions,
        )
    if variance_inflation < 1 or not math.isfinite(variance_inflation):
        raise ValueError("variance inflation must be finite and at least one")
    sample_variance = variance(development_differences)
    upper = sample_variance * variance_inflation
    raw_required = required_session_count(upper, minimum_important_difference)
    required = max(raw_required, minimum_required_sessions)
    if required > cap_sessions:
        return PowerDecision(
            required,
            "INFEASIBLE_UNDERPOWERED",
            upper,
            "required sessions exceed cap",
            distinct_difference_count=distinct_count,
            off_modal_difference_count=off_modal_count,
            minimum_required_sessions=minimum_required_sessions,
        )
    return PowerDecision(
        required,
        "POWER_GATE_PASS",
        upper,
        "within cap after positive required-session floor",
        distinct_difference_count=distinct_count,
        off_modal_difference_count=off_modal_count,
        minimum_required_sessions=minimum_required_sessions,
    )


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
