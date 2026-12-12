"""Type-exact validation helpers for protocol 2.0 scientific machinery."""

from __future__ import annotations

import math
import re
from typing import TypeGuard, cast

from proctor_forge.protocol20 import P20_BOOTSTRAP_SEED

P20_RESAMPLES = 10_000


def _exact_int(value: object) -> TypeGuard[int]:
    return type(value) is int


def _exact_bool(value: object) -> TypeGuard[bool]:
    return type(value) is bool


def _exact_str(value: object) -> TypeGuard[str]:
    return type(value) is str


def _finite_number(value: object) -> TypeGuard[int | float]:
    if type(value) not in (int, float):
        return False
    return math.isfinite(float(cast(int | float, value)))


def _number_vector(name: str, value: object, *, nonempty: bool = True) -> list[float]:
    if type(value) is not list or (nonempty and not value):
        raise ValueError(f"{name} is a list of finite numbers")
    if not all(_finite_number(item) for item in value):
        raise ValueError(f"{name} holds a nonnumeric, boolean or nonfinite loss")
    return [float(item) for item in value]


def _string_vector(name: str, value: object, *, nonempty: bool = True) -> list[str]:
    if type(value) is not list or (nonempty and not value):
        raise ValueError(f"{name} is a list of exact strings")
    if not all(_exact_str(item) and bool(item) for item in value):
        raise ValueError(f"{name} holds a non-string or empty item")
    return list(value)


def _hex_digest(value: object) -> bool:
    return _exact_str(value) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _validate_statistical_inputs(
    floors: object,
    model: object,
    clusters: object,
    resamples: object = P20_RESAMPLES,
    seed: object = P20_BOOTSTRAP_SEED,
) -> tuple[dict[str, list[float]], list[float], list[str], int, int]:
    """Exact typed inputs for row-level losses clustered by exact string keys.

    JSON scientific inputs do not use Python's numeric equality tower: booleans, strings,
    NaN and infinities are not counts, probabilities or losses. This validation is the
    fail-closed boundary for both card arithmetic and future admitted evidence.
    """
    if type(floors) is not dict or not floors:
        raise ValueError("floors is a nonempty dict of loss vectors")
    typed_floors: dict[str, list[float]] = {}
    for name, values in floors.items():
        if not _exact_str(name) or not name:
            raise ValueError("floor names are nonempty exact strings")
        typed_floors[name] = _number_vector(f"floor {name}", values)
    typed_model = _number_vector("model", model)
    typed_clusters = _string_vector("clusters", clusters)
    if not _exact_int(resamples):
        raise ValueError("resamples is an exact integer")
    if resamples <= 0:
        raise ValueError("resamples is a positive exact integer")
    if not _exact_int(seed):
        raise ValueError("bootstrap seed is an exact integer")
    expected = len(typed_clusters)
    if len(typed_model) != expected or any(len(v) != expected for v in typed_floors.values()):
        raise ValueError("every loss vector has exactly one value per cluster row")
    return typed_floors, typed_model, typed_clusters, resamples, seed
