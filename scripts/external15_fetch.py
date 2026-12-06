"""Download the pinned third-party files protocol 1.5 reads, checking every hash.

    python scripts/external15_fetch.py --out /tmp/bfcl15

Writes the v4 live question/answer files, the v3 exact-overlap reference files, and the
bounded eight-generator 2025-12-16 result/score files named by
`evidence/external15/SOURCES.json`. A byte-count or hash mismatch is a structured nonzero
refusal. Standard library only; this is the one protocol-1.5 script that opens a socket.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from proctor_eval.score import ROOT
from proctor_forge.external15 import CATEGORIES, GENERATORS, SNAPSHOT, SOURCES

PINS = ROOT / "evidence" / "external15" / "SOURCES.json"
RAW = "https://raw.githubusercontent.com"


def fail(code: str, message: str, **extra: object) -> None:
    print(json.dumps({"error": code, "message": message, **extra}, sort_keys=True), file=sys.stderr)
    raise SystemExit(2)


def wanted() -> dict[str, str]:
    """Local relative path -> URL."""
    questions, reference, results = (
        SOURCES["questions_v4"],
        SOURCES["overlap_reference_v3"],
        SOURCES["results"],
    )
    out: dict[str, str] = {}
    for category in CATEGORIES:
        name = f"BFCL_v4_{category}.json"
        out[f"questions/{name}"] = (
            f"{RAW}/{questions['repo']}/{questions['commit']}/{questions['path']}/{name}"
        )
        out[f"questions/possible_answer/{name}"] = (
            f"{RAW}/{questions['repo']}/{questions['commit']}/{questions['path']}/possible_answer/{name}"
        )
        for generator in GENERATORS:
            for kind in ("result", "score"):
                tail = f"{kind}/{generator}/live/BFCL_v4_{category}_{kind}.json"
                out[f"results/{SNAPSHOT}/{tail}"] = (
                    f"{RAW}/{results['repo']}/{results['commit']}/{SNAPSHOT}/{tail}"
                )
    for category in ("simple", "multiple"):
        name = f"BFCL_v3_{category}.json"
        out[f"overlap_reference_v3/{name}"] = (
            f"{RAW}/{reference['repo']}/{reference['commit']}/{reference['path']}/{name}"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        pins = json.loads(PINS.read_text())["files"]
    except (OSError, ValueError) as exc:
        fail("pins_unreadable", str(exc), path=str(PINS))
    urls = wanted()
    missing_pin = sorted(set(urls) - set(pins))
    foreign_pin = sorted(set(pins) - set(urls))
    if missing_pin or foreign_pin:
        fail(
            "pin_set_mismatch",
            "the pinned file set does not reproduce the frozen fetch set",
            missing_pin=missing_pin,
            foreign_pin=foreign_pin,
        )
    seen = {}
    for local, url in sorted(urls.items()):
        path = args.out / local
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with urllib.request.urlopen(url, timeout=120) as reply:  # noqa: S310
                    path.write_bytes(reply.read())
            except (OSError, urllib.error.URLError) as exc:
                fail("fetch_failed", str(exc), file=local, url=url)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        seen[local] = {"bytes": len(raw), "sha256": digest}
        if pins[local] != seen[local]:
            fail(
                "hash_mismatch",
                "downloaded file does not match evidence/external15/SOURCES.json",
                expected=pins[local],
                file=local,
                observed=seen[local],
            )
    print(f"{len(seen)} files match")


if __name__ == "__main__":
    main()
