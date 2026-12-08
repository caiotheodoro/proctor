"""Fetch and integrity-pin the four frozen tau-bench trajectory assets for protocol 1.6.

    python scripts/external16_fetch.py --manifest evidence/external16/SOURCES.json

The assets are written outside the repository to ~/.cache/proctor/external16/<commit> unless
`--cache` is given. Byte count, git blob object id, UTF-8, and strict top-level JSON-array
parsing are verified. The script computes SHA-256 mechanically and records it in the manifest;
it prints no trajectory content and performs no census. Standard library only. This is the one
protocol-1.6 stage-0 script that opens a socket.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from proctor_forge.external16 import (
    BASE_URL,
    COMMIT,
    FILES,
    LICENSE_PIN,
    AssetMismatch,
    default_cache_dir,
    strict_json_array,
    verify_asset_bytes,
)


def fail(code: str, message: str, **extra: object) -> None:
    print(json.dumps({"error": code, "message": message, **extra}, sort_keys=True), file=sys.stderr)
    raise SystemExit(2)


def read_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        fail("manifest_unreadable", str(exc), path=str(path))
    if manifest.get("commit") != COMMIT or set(manifest.get("files", {})) != set(FILES):
        fail("manifest_pin_mismatch", "manifest does not name exactly the frozen four-file asset")
    for name, pin in FILES.items():
        for key in ("bytes", "git_blob_sha1"):
            if manifest["files"][name].get(key) != pin[key]:
                fail("manifest_pin_mismatch", "file byte or git object pin differs", file=name)
    for key in ("bytes", "git_blob_sha1", "sha256"):
        if manifest.get("license", {}).get(key) != LICENSE_PIN[key]:
            fail("manifest_pin_mismatch", "license pin differs", key=key)
    return manifest


def fetch_bytes(url: str, path: Path) -> bytes:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(url, timeout=180) as reply:  # noqa: S310
                path.write_bytes(reply.read())
        except (OSError, urllib.error.URLError) as exc:
            fail("fetch_failed", str(exc), url=url)
    try:
        return path.read_bytes()
    except OSError as exc:
        fail("asset_unreadable", str(exc), path=str(path))


def write_manifest(path: Path, manifest: dict) -> None:
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(rendered)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=default_cache_dir())
    args = parser.parse_args()
    manifest = read_manifest(args.manifest)

    verified_files: dict[str, dict] = {}
    for name in sorted(FILES):
        pin = dict(FILES[name])
        if "sha256" in manifest["files"][name]:
            pin["sha256"] = manifest["files"][name]["sha256"]
        raw = fetch_bytes(f"{BASE_URL}/historical_trajectories/{name}", args.cache / name)
        try:
            verified = verify_asset_bytes(raw, pin)
            strict_json_array(raw)
        except AssetMismatch as exc:
            fail("ASSET_MISMATCH", str(exc), file=name)
        verified_files[name] = verified

    license_raw = fetch_bytes(f"{BASE_URL}/LICENSE", args.cache / "LICENSE")
    try:
        license_verified = verify_asset_bytes(license_raw, LICENSE_PIN)
    except AssetMismatch as exc:
        fail("ASSET_MISMATCH", str(exc), file="LICENSE")
    if license_verified["sha256"] != LICENSE_PIN["sha256"]:
        fail("ASSET_MISMATCH", "license SHA-256 mismatch", file="LICENSE")

    for name, verified in verified_files.items():
        manifest["files"][name].update(verified)
    manifest["license"].update(
        {
            "bytes": license_verified["bytes"],
            "sha256": license_verified["sha256"],
            "git_blob_sha1": license_verified["git_blob_sha1"],
        }
    )
    write_manifest(args.manifest, manifest)
    print(json.dumps({"assets_verified": 5, "cache": str(args.cache)}, sort_keys=True))


if __name__ == "__main__":
    main()
