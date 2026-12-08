"""Strict artifact admission for REAL-0.

The loader binds every admitted byte to a manifest and an explicit write log.  It
fails closed for mutation, absence, foreign files, overlapping listings, symlinks,
path escape, and unlogged artifacts.  Admission is mechanical provenance only; it
is not evidence that an operator did not inspect an artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA = "proctor.real0.manifest.v1"


class ArtifactRejection(ValueError):
    """Structured refusal raised before any unadmitted artifact byte is used."""


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def strict_json_loads(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_object_without_duplicate_keys)


@dataclass(frozen=True)
class AdmittedArtifact:
    root: Path
    kind: str
    manifest: dict[str, Any]
    files: dict[str, bytes]

    @property
    def manifest_sha256(self) -> str:
        manifest_path = self.root / "manifest.json"
        return sha256_bytes(manifest_path.read_bytes())


def _reject(reason: str) -> None:
    raise ArtifactRejection(reason)


def _safe_relative(path: str) -> Path:
    """Return the canonical relative path or reject its spelling.

    Canonical POSIX spelling is required lexically: no empty, current, parent, or
    repeated-separator component can be normalized into a second name for a file.
    """

    if not path or path.startswith("/") or "\\" in path:
        _reject(f"foreign, non-portable, or noncanonical artifact path: {path!r}")
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        _reject(f"foreign, escaping, or noncanonical artifact path: {path!r}")
    canonical = "/".join(parts)
    if canonical != path:
        _reject(f"noncanonical artifact path spelling: {path!r}")
    return Path(*parts)


def _assert_no_symlink_ancestors(root: Path) -> None:
    """Reject the root and every ancestor reached through a symlink.

    ``Path.resolve`` would hide the very traversal being rejected, so the lexical
    absolute path is inspected component by component without resolving it first.
    Parent/current components in the root spelling are rejected before absolute-path
    normalization because lexical ``..`` collapse is not safe across symlinks.
    """

    if any(part in {".", ".."} for part in root.parts):
        _reject(f"noncanonical artifact root spelling: {root}")
    absolute = Path(os.path.abspath(os.fspath(root)))
    for candidate in (absolute, *absolute.parents):
        if candidate.is_symlink():
            _reject(f"artifact path has a symlinked ancestor: {candidate}")


def _assert_no_symlink_components(root: Path, rel: Path) -> None:
    cursor = root
    if cursor.is_symlink():
        _reject(f"artifact root is a symlink: {root}")
    for part in rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            _reject(f"artifact path is or traverses a symlink: {rel.as_posix()}")


def write_artifact(root: Path, kind: str, files: dict[str, bytes]) -> dict[str, Any]:
    """Write a deterministic manifestged artifact and return its manifest."""

    _assert_no_symlink_ancestors(root)
    root.mkdir(parents=True, exist_ok=False)
    entries = []
    log = []
    for path in sorted(files):
        rel = _safe_relative(path)
        data = files[path]
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            _reject(f"overlapping artifact output path: {path}")
        target.write_bytes(data)
        target.chmod(0o644)
        entry = {"bytes": len(data), "path": path, "sha256": sha256_bytes(data)}
        entries.append(entry)
        log.append({"event": "write", **entry})
    manifest = {
        "artifact_kind": kind,
        "files": entries,
        "log": log,
        "schema": MANIFEST_SCHEMA,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_bytes(canonical_bytes(manifest))
    manifest_path.chmod(0o644)
    return manifest


def load_artifact(root: Path, expected_kind: str) -> AdmittedArtifact:
    """Strictly admit one artifact directory before its contents are consumed."""

    root = Path(root)
    _assert_no_symlink_ancestors(root)
    if root.is_symlink():
        _reject(f"artifact root is a symlink: {root}")
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink():
        _reject("manifest is a symlink")
    if not manifest_path.is_file():
        _reject("missing manifest.json")
    try:
        manifest = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        _reject(f"manifest is not valid UTF-8 JSON: {exc}")
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        _reject("manifest schema mismatch")
    if manifest.get("artifact_kind") != expected_kind:
        _reject(f"artifact kind mismatch: expected {expected_kind!r}")
    raw_files = manifest.get("files")
    raw_log = manifest.get("log")
    if not isinstance(raw_files, list) or not raw_files:
        _reject("manifest has no file list")
    if not isinstance(raw_log, list):
        _reject("manifest has no write log")

    seen: set[str] = set()
    entries: dict[str, dict[str, Any]] = {}
    for item in raw_files:
        if not isinstance(item, dict) or set(item) != {"bytes", "path", "sha256"}:
            _reject("manifest file entry has foreign or missing keys")
        path = item["path"]
        if not isinstance(path, str):
            _reject("manifest path is not a string")
        canonical_path = _safe_relative(path).as_posix()
        if canonical_path in seen:
            _reject(f"overlapping manifest file entry: {canonical_path}")
        seen.add(canonical_path)
        entries[canonical_path] = item

    logged_paths: set[str] = set()
    for item in raw_log:
        if not isinstance(item, dict) or set(item) != {"bytes", "event", "path", "sha256"}:
            _reject("write-log entry has foreign or missing keys")
        if item.get("event") != "write":
            _reject(f"unrecognized write-log event: {item.get('event')!r}")
        path = item.get("path")
        if not isinstance(path, str) or path not in entries:
            _reject("write log names a foreign or missing artifact")
        if path in logged_paths:
            _reject(f"overlapping write-log entry: {path}")
        logged_paths.add(path)
        expected = entries[path]
        if item["bytes"] != expected["bytes"] or item["sha256"] != expected["sha256"]:
            _reject(f"write log does not match manifest for {path}")
    if logged_paths != set(entries):
        _reject("unlogged artifact in manifest file list")

    files: dict[str, bytes] = {}
    for path, entry in entries.items():
        rel = _safe_relative(path)
        _assert_no_symlink_components(root, rel)
        target = root / rel
        if not target.is_file():
            _reject(f"missing artifact file: {path}")
        data = target.read_bytes()
        if len(data) != entry["bytes"]:
            _reject(f"mutated artifact length: {path}")
        if sha256_bytes(data) != entry["sha256"]:
            _reject(f"mutated artifact hash: {path}")
        files[path] = data

    unexpected: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        for dirname in dirnames:
            candidate = base / dirname
            if candidate.is_symlink():
                _reject(f"symlinked artifact directory: {candidate.relative_to(root).as_posix()}")
        for filename in filenames:
            candidate = base / filename
            rel = candidate.relative_to(root).as_posix()
            if candidate.is_symlink():
                _reject(f"symlinked artifact file: {rel}")
            if rel != "manifest.json" and rel not in entries:
                unexpected.append(rel)
    if unexpected:
        _reject(f"foreign unlogged artifact files: {sorted(unexpected)}")
    return AdmittedArtifact(root=root, kind=expected_kind, manifest=manifest, files=files)


def parse_jsonl_bytes(
    data: bytes, name: str, validator: Callable[[Any], list[str]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        _reject(f"{name} is not UTF-8: {exc}")
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line:
            _reject(f"{name}:{line_number} is empty")
        try:
            row = strict_json_loads(line)
        except ValueError as exc:
            _reject(f"{name}:{line_number} is not JSON: {exc}")
        errors = validator(row)
        if errors:
            _reject(f"{name}:{line_number} schema rejection: {'; '.join(errors)}")
        rows.append(row)
    return rows


def single_jsonl_rows(
    artifact: AdmittedArtifact,
    filename: str,
    validator: Callable[[Any], list[str]],
) -> list[dict[str, Any]]:
    if set(artifact.files) != {filename}:
        _reject(f"{artifact.kind} does not contain exactly {filename}")
    return parse_jsonl_bytes(artifact.files[filename], filename, validator)


def assert_unique_key(rows: list[dict[str, Any]], key: str, artifact_name: str) -> None:
    seen: set[Any] = set()
    for row in rows:
        value = row.get(key)
        if value in seen:
            _reject(f"overlapping rows in {artifact_name}: duplicate {key}")
        seen.add(value)


def assert_exact_key_sets(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    key: str,
    left_name: str,
    right_name: str,
) -> None:
    left_keys = {row.get(key) for row in left}
    right_keys = {row.get(key) for row in right}
    if len(left_keys) != len(left):
        _reject(f"overlapping rows in {left_name}")
    if len(right_keys) != len(right):
        _reject(f"overlapping rows in {right_name}")
    missing = sorted(left_keys - right_keys)
    foreign = sorted(right_keys - left_keys)
    if missing or foreign:
        _reject(f"{left_name}/{right_name} key mismatch: missing={missing} foreign={foreign}")


def assert_disjoint_key_sets(parts: list[tuple[str, list[dict[str, Any]]]], key: str) -> None:
    """Reject overlap across independently admitted artifact parts."""

    owner: dict[Any, str] = {}
    for name, rows in parts:
        for row in rows:
            value = row.get(key)
            if value in owner:
                _reject(f"overlapping artifacts {owner[value]!r} and {name!r} on {key}")
            owner[value] = name
