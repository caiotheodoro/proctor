"""What a run cost, measured by the process that ran it. Nothing here is an estimate."""

from __future__ import annotations

import platform
import resource
import statistics
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import metadata

LIBRARIES = (
    "torch",
    "transformers",
    "jinja2",
    "peft",
    "bitsandbytes",
    "trl",
    "datasets",
    "accelerate",
)


def versions() -> dict[str, str | None]:
    """Installed version of each training library, None when it is not installed."""
    out: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def gpu() -> dict | None:
    """Device name and peak memory from torch, or None when there is no CUDA device."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return {
        "name": torch.cuda.get_device_name(0),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(0) / 2**20, 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved(0) / 2**20, 1),
        "total_mb": round(torch.cuda.get_device_properties(0).total_memory / 2**20, 1),
    }


def peak_rss_mb() -> float:
    """Peak resident set of this process. `ru_maxrss` is kilobytes on Linux, bytes on macOS."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10), 1)


class Meter:
    """Wall-clock and process CPU seconds per named phase."""

    def __init__(self) -> None:
        self.phases: dict[str, dict[str, float]] = {}

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            self.phases[name] = {
                "cpu_s": round(time.process_time() - cpu, 3),
                "wall_s": round(time.perf_counter() - wall, 3),
            }

    def report(self) -> dict:
        return {
            "gpu": gpu(),
            "peak_rss_mb": peak_rss_mb(),
            "phases": self.phases,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "versions": versions(),
            "wall_s": round(sum(item["wall_s"] for item in self.phases.values()), 3),
        }


def reward_summary(calls: list[list[float]]) -> dict:
    """Per-group reward spread for GRPO. A group whose rewards are all equal has no gradient."""
    spreads = [statistics.pstdev(group) if group else 0.0 for group in calls]
    return {
        "completions": sum(len(group) for group in calls),
        "dead_groups": sum(1 for spread in spreads if spread == 0.0),
        "groups": len(calls),
        "reward_sd": [round(spread, 6) for spread in spreads],
        "rewards": calls,
    }
