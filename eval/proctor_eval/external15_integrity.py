"""Protocol 1.5 strict artifact parsing and evidence admission."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from proctor_judge.completions import sha256_of

from proctor_eval.evidence_manifests import (
    EXTERNAL15_MANIFEST_REGISTERED_SCHEMA,
    EXTERNAL15_MANIFEST_SCHEMA,
    EXTERNAL15_SESSION_REGISTERED_SCHEMA,
    EXTERNAL15_SESSION_SCHEMA,
    exact_schema_errors,
    validate_external15_sessions,
)
from proctor_eval.external13 import (
    Row,
    task_list_sha256,
)
from proctor_eval.external15_spec import (
    COMPLETION_ROW_KEYS,
    DECODE_TASKS_SHA256,
    EVIDENCE,
    MODEL_ARMS,
    MODEL_FILE,
    PROMPTS,
    REGISTERED_DECODING,
    REGISTERED_EVIDENCE_ROLE,
    REGISTERED_RUNTIME,
    ROUND26_DEMOTED_ARTIFACT_SHA256,
)
from proctor_eval.protocol_common import (
    schema_sha,
    system_sha,
)
from proctor_eval.provenance import (
    _decoding_bound_p15,
    _effort_bound_p15,
    _session_provenance_bound_p15,
    reconcile_sessions,
    reconciliation_is_explicit,
)
from proctor_eval.strict_json import (
    strict_json_lines,
    strict_json_loads,
    strict_json_value_equal,
)


def _scan_artifact_entries(folder: Path) -> list[tuple[str, str]]:
    """Recursively classify an artifact tree without following any symlink.

    Admission is fail-closed over filesystem type, not merely over the two common
    cases of regular file and directory. Broken symlinks, valid symlinks, sockets,
    FIFOs, devices and unreadable/unclassifiable entries are all explicit entries.
    """
    entries: list[tuple[str, str]] = []

    def walk(directory: Path, prefix: str) -> None:
        try:
            children = list(os.scandir(directory))
        except OSError:
            entries.append((prefix or directory.name, "unreadable directory"))
            return
        for child in children:
            relative = f"{prefix}/{child.name}" if prefix else child.name
            try:
                if child.is_symlink():
                    kind = "broken symlink" if not os.path.exists(child.path) else "symlink"
                elif child.is_dir(follow_symlinks=False):
                    kind = "directory"
                elif child.is_file(follow_symlinks=False):
                    kind = "file"
                else:
                    kind = "nonregular entry"
            except OSError:
                kind = "unclassifiable entry"
            entries.append((relative, kind))
            if kind == "directory":
                walk(Path(child.path), relative)

    walk(folder, "")
    return sorted(entries)


def foreign_artifact_entry_reasons(folder: Path) -> list[str]:
    """Fail closed unless the root has exactly the three canonical regular files."""
    canonical = {"manifest.json", "completions.jsonl", "sessions.jsonl"}
    try:
        scanned = _scan_artifact_entries(folder)
    except OSError as exc:
        return [f"artifact folder cannot be scanned fail-closed: {exc}"]
    foreign = [
        f"{name} ({kind})" for name, kind in scanned if not (name in canonical and kind == "file")
    ]
    if foreign:
        return ["foreign artifact entries in arm folder: " + ",".join(foreign)]
    return []


def frame_hashes(evidence: Path = EVIDENCE) -> dict[str, str]:
    folder = evidence / "eval"
    names = {"dropped": "dropped.json", "items": "items.jsonl", "traces": "traces.jsonl"}
    return {name: sha256_of(folder / filename) for name, filename in names.items()}


def source_manifest_sha256(evidence: Path = EVIDENCE) -> str:
    return sha256_of(evidence / "SOURCES.json")


def bound_arm_artifact(
    folder: Path,
    name: str,
    want_ids: list[str],
    role: str,
    threads: int,
    expected_frame: dict[str, str],
    expected_task_list_sha256: str,
    expected_source_manifest_sha256: str,
    legacy_round26: bool = False,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate one finished arm artifact against every label-free strict binding.

    This is the single artifact-boundary implementation used by both scoring admission
    and the pre-inference p14 predecessor gate. It does not inspect checker labels; the
    caller supplies the expected task order and frame hashes appropriate to its context.
    """
    reasons: list[str] = []
    canonical = {"manifest.json", "completions.jsonl", "sessions.jsonl"}
    if folder.is_symlink():
        return None, ["arm folder itself is a symlink, not a canonical artifact directory"]
    if not folder.exists():
        return None, ["manifest.json and completions.jsonl are not both present"]
    scanned_entries = _scan_artifact_entries(folder)
    entry_kinds = dict(scanned_entries)
    foreign = [
        f"{entry_name} ({kind})"
        for entry_name, kind in scanned_entries
        if not (entry_name in canonical and kind == "file")
    ]
    if foreign:
        reasons.append("foreign artifact entries in arm folder: " + ",".join(foreign))
    missing_or_nonregular = sorted(
        filename for filename in canonical if entry_kinds.get(filename) != "file"
    )
    if missing_or_nonregular:
        return None, [
            *reasons,
            "canonical artifact files are absent or are not regular non-symlink files: "
            + ",".join(missing_or_nonregular),
        ]
    if legacy_round26:
        expected_hashes = ROUND26_DEMOTED_ARTIFACT_SHA256.get(name, {})
        drifted = sorted(
            filename
            for filename in canonical
            if hashlib.sha256((folder / filename).read_bytes()).hexdigest()
            != expected_hashes.get(filename)
        )
        if drifted:
            return None, [
                *reasons,
                "round-26 legacy compatibility requires exact pinned artifact bytes; "
                "drifted: " + ",".join(drifted),
            ]

    manifest_path = folder / "manifest.json"
    completions_path = folder / "completions.jsonl"
    sessions_path = folder / "sessions.jsonl"
    try:
        manifest = strict_json_loads(manifest_path.read_text())
        raw = completions_path.read_bytes()
        lines = strict_json_lines(raw.decode(), "completions.jsonl")
        session_records = strict_json_lines(sessions_path.read_text(), "sessions.jsonl")
    except (ValueError, UnicodeDecodeError) as exc:
        return None, [*reasons, f"arm artifact is not strict parseable JSON/JSONL: {exc}"]
    if not isinstance(manifest, dict):
        return None, [*reasons, "arm artifact manifest is not a JSON object"]
    manifest_schema = (
        EXTERNAL15_MANIFEST_SCHEMA if legacy_round26 else EXTERNAL15_MANIFEST_REGISTERED_SCHEMA
    )
    session_schema = (
        EXTERNAL15_SESSION_SCHEMA if legacy_round26 else EXTERNAL15_SESSION_REGISTERED_SCHEMA
    )
    manifest_shape_errors = exact_schema_errors(manifest, manifest_schema, "protocol-1.5 manifest")
    session_shape_errors = validate_external15_sessions(
        folder, manifest, "protocol-1.5 evidence", session_schema
    )

    prompt_id = MODEL_ARMS[name]
    prompt = PROMPTS[prompt_id]
    ids = [line.get("task_id") if isinstance(line, dict) else None for line in lines]
    sessions = manifest.get("sessions")
    recon = manifest.get("effort_reconciliation")
    reconciliation_sessions = (
        [item for item in sessions if isinstance(item, dict)] if isinstance(sessions, list) else []
    )
    expected_recon = reconcile_sessions(ids, reconciliation_sessions, name)
    prompt_block = manifest.get("prompt")
    if not isinstance(prompt_block, dict):
        prompt_block = {}
    decoding = manifest.get("decoding")
    if not isinstance(decoding, dict):
        decoding = {}
    schema_digest = schema_sha(prompt["schema"])
    checks: dict[str, bool] = {
        "exact_manifest_container": not manifest_shape_errors,
        "exact_session_containers": not session_shape_errors,
        "arm": manifest.get("arm") == name,
        "completions_sha256": manifest.get("completions_sha256") == hashlib.sha256(raw).hexdigest(),
        "completion_count": len(lines) == len(want_ids),
        "completion_row_keys": all(
            isinstance(line, dict) and set(line) == COMPLETION_ROW_KEYS for line in lines
        ),
        "completion_strings": all(
            isinstance(line, dict) and isinstance(line.get("completion"), str) for line in lines
        ),
        "decoding": _decoding_bound_p15(
            decoding,
            threads,
            schema_digest=schema_digest,
            metadata_required=True,
            legacy_round26=legacy_round26,
        ),
        "decode_task_list_sha256": manifest.get("decode_task_list_sha256") == DECODE_TASKS_SHA256,
        "effort": isinstance(sessions, list)
        and bool(sessions)
        and all(isinstance(item, dict) for item in sessions)
        and _effort_bound_p15(manifest.get("effort", {}), sessions, legacy_round26=legacy_round26),
        "evidence_role": manifest.get("evidence_role") == role,
        "frame_sha256": manifest.get("frame_sha256") == expected_frame,
        "model": manifest.get("model") == MODEL_FILE,
        "model_file_sha256": manifest.get("model_file_sha256") == MODEL_FILE["file_sha256"],
        "n": manifest.get("n") == len(want_ids),
        "prompt_id": prompt_block.get("id") == prompt_id,
        "prompt_system": prompt_block.get("system_sha256") == system_sha(prompt["system"]),
        "prompt_version": prompt_block.get("version") == prompt["version"],
        "protocol": manifest.get("protocol") == "1.5",
        "response_schema": decoding.get("response_schema_sha256") == schema_digest,
        "runtime": manifest.get("runtime") == REGISTERED_RUNTIME,
        "session_log": strict_json_value_equal(session_records, sessions),
        "session_provenance": isinstance(sessions, list)
        and bool(sessions)
        and all(isinstance(item, dict) for item in sessions)
        and _session_provenance_bound_p15(
            sessions,
            threads,
            ids,
            expected_frame,
            schema_digest=schema_digest,
            legacy_round26=legacy_round26,
        ),
        "source_manifest": manifest.get("source_manifest_sha256")
        == expected_source_manifest_sha256,
        "split": manifest.get("split") == "eval",
        "task_ids": ids == want_ids,
        "task_list_sha256": manifest.get("task_list_sha256") == expected_task_list_sha256,
    }
    recon_ok = (
        isinstance(sessions, list)
        and bool(sessions)
        and all(isinstance(item, dict) for item in sessions)
        and reconciliation_is_explicit(expected_recon)
        and expected_recon["unlogged_rows"] == 0
        and recon == expected_recon
    )
    checks["effort_reconciliation"] = recon_ok
    reasons.extend(f"binding failed: {key}" for key, ok in checks.items() if not ok)
    if reasons:
        return None, reasons
    return {
        "completion_rows": lines,
        "manifest": manifest,
        "raw_completions": raw,
        "session_records": session_records,
    }, []


def load_arm_with_reasons(
    folder: Path,
    name: str,
    rows: list[Row],
    role: str,
    threads: int,
    evidence: Path = EVIDENCE,
    legacy_round26: bool = False,
    *,
    frame_hash_reader: Callable[[Path], dict[str, str]] | None = None,
    source_manifest_reader: Callable[[Path], str] | None = None,
) -> tuple[tuple[dict, list[str]] | None, list[str]]:
    """Strictly bound arm, or structured reasons it is not evidence."""
    want_ids = [trace["trace_id"] for _, trace in rows]
    frame_reader = frame_hashes if frame_hash_reader is None else frame_hash_reader
    source_reader = (
        source_manifest_sha256 if source_manifest_reader is None else source_manifest_reader
    )
    artifact, reasons = bound_arm_artifact(
        folder,
        name,
        want_ids,
        role,
        threads,
        frame_reader(evidence),
        task_list_sha256(rows),
        source_reader(evidence),
        legacy_round26=legacy_round26,
    )
    if artifact is None:
        return None, reasons
    manifest = artifact["manifest"]
    lines = artifact["completion_rows"]
    return (manifest, [line["completion"] for line in lines]), []


def load_arm(
    folder: Path,
    name: str,
    rows: list[Row],
    evidence: Path = EVIDENCE,
    *,
    frame_hash_reader: Callable[[Path], dict[str, str]] | None = None,
    source_manifest_reader: Callable[[Path], str] | None = None,
) -> tuple[tuple[dict, list[str]] | None, list[str]]:
    return load_arm_with_reasons(
        folder,
        name,
        rows,
        REGISTERED_EVIDENCE_ROLE,
        REGISTERED_DECODING["threads"],
        evidence,
        frame_hash_reader=frame_hash_reader,
        source_manifest_reader=source_manifest_reader,
    )


def load_round26_descriptive_arm(
    folder: Path, name: str, rows: list[Row], evidence: Path = EVIDENCE
) -> tuple[tuple[dict, list[str]] | None, list[str]]:
    """Load only the byte-pinned round-26 mixed-thread artifacts as descriptive evidence.

    This compatibility path is deliberately narrower than registered admission: exact
    SHA-256 values for all three canonical files are required, and the legacy decode
    object must omit n_threads_batch. The preserved bytes therefore cannot become a
    generic template for future evidence.
    """
    expected = ROUND26_DEMOTED_ARTIFACT_SHA256.get(name)
    if expected is None:
        return None, ["not a byte-pinned round-26 descriptive arm"]
    mismatched = []
    for filename, digest in sorted(expected.items()):
        path = folder / filename
        try:
            observed = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            observed = None
        if observed != digest:
            mismatched.append(filename)
    if mismatched:
        return None, [
            "round-26 descriptive artifact bytes do not match their pinned demotion hashes: "
            + ",".join(sorted(mismatched))
        ]
    return load_arm_with_reasons(
        folder,
        name,
        rows,
        REGISTERED_EVIDENCE_ROLE,
        REGISTERED_DECODING["threads"],
        evidence,
        legacy_round26=True,
    )
