"""Second readings of a paired cluster difference: a t interval, leave-one-cluster-out, and
the percentile bootstrap at other seeds. Used by protocol 1.3 as registered descriptive
fields, and by `proctor_eval.sensitivity12` post hoc on the protocol 1.2 tests.

Standard library only. The t quantile is found by bisection on a Simpson integral of the
density, so no figure here depends on a numerical package's version.
"""

from __future__ import annotations

import functools
import math
import statistics
from typing import Any

from proctor_eval.stress import RESAMPLES, cluster_interval

SEEDS = tuple(range(1, 21))


def cluster_diffs(left: list[float], right: list[float], clusters: list[str]) -> list[float]:
    """Mean paired difference inside each cluster, in sorted cluster order."""
    sums: dict[str, list[float]] = {}
    for a, b, name in zip(left, right, clusters, strict=True):
        part = sums.setdefault(name, [0.0, 0])
        part[0] += a - b
        part[1] += 1
    return [sums[name][0] / sums[name][1] for name in sorted(sums)]


def _t_cdf(x: float, df: int, steps: int = 4000) -> float:
    if x == 0:
        return 0.5
    norm = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def density(t: float) -> float:
        return norm * (1 + t * t / df) ** (-(df + 1) / 2)

    width = abs(x) / steps
    total = density(0.0) + density(abs(x))
    for k in range(1, steps):
        total += (4 if k % 2 else 2) * density(k * width)
    area = total * width / 3
    return 0.5 + area if x > 0 else 0.5 - area


@functools.cache
def t_quantile(p: float, df: int) -> float:
    lo, hi = 0.0, 1000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def t_interval(diffs: list[float], level: float) -> dict[str, Any]:
    """Student interval on the cluster means, each cluster weighted equally."""
    n = len(diffs)
    mean = statistics.fmean(diffs)
    half = t_quantile(1 - (1 - level) / 2, n - 1) * statistics.stdev(diffs) / math.sqrt(n)
    lo, hi = mean - half, mean + half
    return {
        "df": n - 1,
        "hi": round(hi, 6),
        "lo": round(lo, 6),
        "mean_of_cluster_means": round(mean, 6),
        "outcome": "below" if hi < 0 else "above" if lo > 0 else "includes_zero",
    }


def leave_one_out(diffs: list[float], level: float) -> dict[str, Any]:
    """The t interval again with each cluster removed in turn."""
    outcomes: dict[str, int] = {}
    means = []
    for skip in range(len(diffs)):
        rest = diffs[:skip] + diffs[skip + 1 :]
        outcome = t_interval(rest, level)["outcome"]
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        means.append(statistics.fmean(rest))
    return {
        "max_mean": round(max(means), 6),
        "min_mean": round(min(means), 6),
        "outcomes": dict(sorted(outcomes.items())),
        "runs": len(diffs),
    }


def seed_sensitivity(
    left: list[float], right: list[float], clusters: list[str], level: float
) -> dict[str, Any]:
    """The percentile cluster bootstrap at 20 other seeds."""
    outcomes: dict[str, int] = {}
    los, his = [], []
    for seed in SEEDS:
        got = cluster_interval(left, right, clusters, level, resamples=RESAMPLES, seed=seed)
        outcomes[got["outcome"]] = outcomes.get(got["outcome"], 0) + 1
        los.append(got["lo"])
        his.append(got["hi"])
    return {
        "max_hi": max(his),
        "max_lo": max(los),
        "min_hi": min(his),
        "min_lo": min(los),
        "outcomes": dict(sorted(outcomes.items())),
        "seeds": len(SEEDS),
    }


def second_readings(
    left: list[float], right: list[float], clusters: list[str], level: float
) -> dict[str, Any]:
    diffs = cluster_diffs(left, right, clusters)
    return {
        "bootstrap_other_seeds": seed_sensitivity(left, right, clusters, level),
        "leave_one_cluster_out": leave_one_out(diffs, level),
        "t_interval": t_interval(diffs, level),
    }


def exact_sign_p(positive: int, negative: int) -> float:
    """Two-sided exact binomial p for `positive` against `negative` at one half. Ties dropped."""
    n = positive + negative
    if n == 0:
        return 1.0
    k = max(positive, negative)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n
    return round(min(1.0, 2 * tail), 6)
