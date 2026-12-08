"""Run the aggregate-only protocol-1.6 stage-0 census feasibility artifact.

    PYTHONPATH=schema:forge:oracle:eval:baselines/schema_check:baselines/judge \
        uv run python scripts/external16_feasibility.py \
        --manifest evidence/external16/SOURCES.json --out evidence/external16/FEASIBILITY.json

The command verifies the pinned bytes and strict JSON shape, computes the mechanical census,
and writes only aggregate counts/reason counts/missing combinations/composite hashes. It never
prints or writes row-level rewards, record-level outcome lists, confusion tables, prompts,
ledger text, model outputs, or outcome distributions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from proctor_forge.external16 import (
    COMMIT,
    FILES,
    LICENSE_PIN,
    AssetMismatch,
    census,
    default_cache_dir,
    feasibility_object,
    strict_json_array,
    validate_manifest_immutable_pins,
    verify_asset_bytes,
)


def fail(code: str, message: str, **extra: object) -> None:
    print(json.dumps({"error": code, "message": message, **extra}, sort_keys=True), file=sys.stderr)
    raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=default_cache_dir())
    args = parser.parse_args()

    try:
        manifest = json.loads(args.manifest.read_text())
    except (OSError, ValueError) as exc:
        fail("manifest_unreadable", str(exc), path=str(args.manifest))
    pin_error = validate_manifest_immutable_pins(manifest)
    if pin_error is not None:
        fail("manifest_pin_mismatch", pin_error)

    parsed: dict[str, list] = {}
    source_files = []
    for name in sorted(FILES):
        supplied_pin = manifest["files"][name]
        if "sha256" not in supplied_pin:
            fail("manifest_incomplete", "fetch must record SHA-256 before census", file=name)
        pin = dict(FILES[name])
        pin["sha256"] = supplied_pin["sha256"]
        path = args.cache / name
        try:
            raw = path.read_bytes()
        except OSError as exc:
            fail("asset_unreadable", str(exc), path=str(path))
        try:
            verified = verify_asset_bytes(raw, pin)
            rows = strict_json_array(raw)
        except AssetMismatch as exc:
            fail("ASSET_MISMATCH", str(exc), file=name)
        parsed[path.stem] = rows
        source_files.append(
            {
                "path": name,
                "bytes": verified["bytes"],
                "sha256": verified["sha256"],
                "git_blob_sha1": verified["git_blob_sha1"],
            }
        )

    license_path = args.cache / "LICENSE"
    try:
        license_raw = license_path.read_bytes()
        license_verified = verify_asset_bytes(license_raw, LICENSE_PIN)
    except (OSError, AssetMismatch) as exc:
        fail("ASSET_MISMATCH", str(exc), file="LICENSE")
    if license_verified["sha256"] != LICENSE_PIN["sha256"]:
        fail("ASSET_MISMATCH", "license SHA-256 mismatch", file="LICENSE")

    try:
        result = census(parsed)
    except AssetMismatch as exc:
        fail("ASSET_MISMATCH", str(exc))

    artifact = feasibility_object(result)
    artifact["sources"] = {
        "commit": COMMIT,
        "files": source_files,
        "license": {"bytes": license_verified["bytes"], "sha256": license_verified["sha256"]},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    summary = {
        "out": str(args.out),
        "verdict": artifact["verdict"],
        "admitted_records": artifact["feasibility"]["admitted_records"],
        "clusters": artifact["feasibility"]["clusters"],
        "pair_eligible_clusters": artifact["feasibility"]["pair_eligible_clusters"],
    }
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
