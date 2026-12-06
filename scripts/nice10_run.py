"""Run one Python script at exact niceness 10, or fail before importing it.

POSIX `nice -n 10` is an increment, not an absolute value: a shell already running at
niceness 10 would otherwise start the decode at 19. This wrapper adjusts by the difference
when the operating system permits it. If the process starts above 10 and lacks permission to
lower the numeric niceness, it fails closed rather than misrecording runtime provenance.
"""

from __future__ import annotations

import json
import os
import runpy
import sys


def main() -> None:
    if len(sys.argv) < 2:
        print(
            json.dumps({"error": "nice10_usage", "message": "no script was supplied"}),
            file=sys.stderr,
        )
        raise SystemExit(2)
    current = os.nice(0)
    delta = 10 - current
    try:
        if delta:
            os.nice(delta)
    except PermissionError:
        print(
            json.dumps(
                {
                    "error": "niceness_unattainable",
                    "message": "cannot set exact niceness 10 without privilege",
                    "observed": current,
                    "registered": 10,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        raise SystemExit(2) from None
    if os.nice(0) != 10:
        print(
            json.dumps(
                {
                    "error": "niceness_mismatch",
                    "message": "exact niceness 10 was not reached",
                    "observed": os.nice(0),
                    "registered": 10,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        raise SystemExit(2)
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
