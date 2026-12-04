"""Download the pinned third-party files protocol 1.3 reads, and check each against a hash.

    python scripts/external13_fetch.py --out /tmp/bfcl

Writes `<out>/questions/BFCL_v3_{simple,multiple}.json` and
`<out>/results/2025-06-14/{result,score}/<generator>/BFCL_v3_{simple,multiple}_{result,score}.json`
from the two commits in `proctor_forge.external.SOURCES`. Every file's SHA-256 is compared with
`evidence/external13/SOURCES.json`; a mismatch is an error. `--record` writes that file
instead, and is how it was first made. Both repositories are Apache-2.0; the files are not
copied into this tree, only the rows `proctor_forge.external` keeps (`NOTICE`).

Standard library only. This is the one script of protocol 1.3 that opens a socket.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from proctor_eval.score import ROOT
from proctor_forge.external import CATEGORIES, GENERATORS, SNAPSHOT, SOURCES

PINS = ROOT / "evidence" / "external13" / "SOURCES.json"
RAW = "https://raw.githubusercontent.com"


def wanted() -> dict[str, str]:
    """Local relative path -> URL."""
    questions, results = SOURCES["questions"], SOURCES["results"]
    out = {}
    for category in CATEGORIES:
        name = f"BFCL_v3_{category}.json"
        out[f"questions/{name}"] = (
            f"{RAW}/{questions['repo']}/{questions['commit']}/{questions['path']}/{name}"
        )
        for generator in GENERATORS:
            for kind in ("result", "score"):
                tail = f"{kind}/{generator}/BFCL_v3_{category}_{kind}.json"
                out[f"results/{SNAPSHOT}/{tail}"] = (
                    f"{RAW}/{results['repo']}/{results['commit']}/{SNAPSHOT}/{tail}"
                )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    pins = {} if args.record else json.loads(PINS.read_text())["files"]
    seen = {}
    for local, url in sorted(wanted().items()):
        path = args.out / local
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=120) as reply:  # noqa: S310
                path.write_bytes(reply.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        seen[local] = {"bytes": path.stat().st_size, "sha256": digest}
        if not args.record and pins.get(local) != seen[local]:
            raise SystemExit(f"{local}: does not match evidence/external13/SOURCES.json")
    if args.record:
        PINS.parent.mkdir(parents=True, exist_ok=True)
        PINS.write_text(
            json.dumps({"files": seen, "sources": SOURCES}, indent=2, sort_keys=True) + "\n"
        )
    print(f"{len(seen)} files {'recorded' if args.record else 'match'}")


if __name__ == "__main__":
    main()
