"""Validate that protocol 1.6 remains a read-only stage-0 surface.

This command is deliberately not a regeneration of the census. It reads only committed
repository files, verifies their pinned bytes and aggregate-only shape, and writes nothing.
It does not open the cached tau-bench trajectories, open a socket, call a model, or run
inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROTOCOL_PATH = Path("docs/PRE-REGISTRATION-1.6.md")
SOURCES_PATH = Path("evidence/external16/SOURCES.json")
FEASIBILITY_PATH = Path("evidence/external16/FEASIBILITY.json")
FINAL_CARD_PATH = Path("EXTERNAL16_CARD.json")

PINNED_SHA256 = {
    PROTOCOL_PATH: "8344fa9bbf7b53cdece50548a21eee4fe34d4ae9ac514eb475e993593d8f8c8d",
    SOURCES_PATH: "f20296522c4186936afdf573481184f8c4aa144a2e67113b600bd00da29567a3",
    FEASIBILITY_PATH: "ad556521ebf495751c75bd25d6b3959104139debde21a0b092aac2ec60a7dbd8",
}
EXPECTED_EVIDENCE_FILES = sorted(path.name for path in (SOURCES_PATH, FEASIBILITY_PATH))
EXPECTED_SOURCE_FILES = {
    "gpt-4o-airline.json",
    "gpt-4o-retail.json",
    "sonnet-35-new-airline.json",
    "sonnet-35-new-retail.json",
}
EXPECTED_TOP_LEVEL_KEYS = {
    "census",
    "construction_hashes",
    "feasibility",
    "protocol",
    "sources",
    "stage",
    "status",
    "verdict",
}
EXPECTED_CENSUS_KEYS = {
    "records",
    "admitted_records",
    "clusters",
    "mixed_clusters",
    "pair_eligible_clusters",
    "exclusions",
    "coverage",
    "duplicates",
}
EXPECTED_FEASIBILITY_KEYS = {
    "admitted_records",
    "clusters",
    "pair_eligible_clusters",
    "exclusions_total",
    "duplicates",
    "missing_combinations",
    "exclusion_reasons",
    "proceeded",
}
EXPECTED_COUNTS = {
    ("census", "records"): 1980,
    ("census", "admitted_records"): 1854,
    ("census", "clusters"): 156,
    ("census", "mixed_clusters"): 117,
    ("census", "pair_eligible_clusters"): 116,
    ("census", "coverage", "missing_combinations"): 0,
    ("census", "coverage", "powered_sample_clusters"): 83,
    ("census", "exclusions", "total"): 126,
    ("census", "duplicates", "excluded"): 0,
    ("feasibility", "admitted_records"): 1854,
    ("feasibility", "clusters"): 156,
    ("feasibility", "pair_eligible_clusters"): 116,
    ("feasibility", "exclusions_total"): 126,
    ("feasibility", "duplicates"): 0,
}
FORBIDDEN_ROW_KEYS = {
    "record_id",
    "pass_record_id",
    "fail_record_id",
    "reward",
    "reward_info",
    "gt_data_hash",
    "traj",
    "prompt",
    "completion",
    "completions",
    "ledger",
    "confusion",
    "prediction",
    "predictions",
}
TERMINAL_STATES = {
    "COMPLETE",
    "ASSET_MISMATCH",
    "INSUFFICIENT_MIXED_CLUSTERS",
    "UNDERPOWERED",
    "ADAPTER_INVALID",
    "BUDGET_INFEASIBLE",
    "DECODE_INCOMPLETE",
    "ARTIFACT_REJECTED",
}


class ReadOnlyValidationError(ValueError):
    """The read-only frozen surface is missing, mutated, or no longer stage-0 only."""

    def __init__(self, failures: list[str]) -> None:
        self.failures = failures
        super().__init__("; ".join(failures))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-strict JSON constant: {value}")


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _value in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate JSON object key")
    return dict(pairs)


def strict_json_object(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_constant,
        object_pairs_hook=_object_without_duplicates,
    )


def _get(value: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = value
    for part in path:
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _scan_forbidden_rows(value: Any, path: str = "") -> list[str]:
    failures: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            if key in FORBIDDEN_ROW_KEYS:
                failures.append(f"row-level or outcome-bearing key is present: {child_path}")
            failures.extend(_scan_forbidden_rows(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            failures.extend(_scan_forbidden_rows(child, f"{path}[{index}]"))
    elif isinstance(value, str) and "|ord=" in value:
        failures.append(f"record identifier shape is present at {path}")
    return failures


def validate_feasibility_shape(artifact: Any) -> list[str]:
    """Return semantic boundary failures in the committed aggregate-only artifact."""

    failures: list[str] = []
    if not isinstance(artifact, dict):
        return ["feasibility artifact is not a JSON object"]
    if set(artifact) != EXPECTED_TOP_LEVEL_KEYS:
        failures.append("feasibility artifact top-level key set is not the frozen stage-0 set")
    if artifact.get("protocol") != "1.6.0":
        failures.append("feasibility artifact protocol is not 1.6.0")
    if artifact.get("stage") != "external16-stage0":
        failures.append("feasibility artifact stage is not external16-stage0")
    if artifact.get("verdict") != "FEASIBLE":
        failures.append("read-only boundary requires verdict FEASIBLE")
    if artifact.get("status") is not None:
        failures.append("stage-0 permission status is not null")
    if artifact.get("status") in TERMINAL_STATES:
        failures.append("a final measurement terminal state is present in the stage-0 artifact")

    for path, expected in EXPECTED_COUNTS.items():
        if _get(artifact, path) != expected:
            failures.append(f"aggregate count {'.'.join(path)} is not the pinned stage-0 value")
    feasibility = artifact.get("feasibility")
    if not isinstance(feasibility, dict):
        failures.append("feasibility block is not an object")
    else:
        if set(feasibility) != EXPECTED_FEASIBILITY_KEYS:
            failures.append("feasibility block key set is not the frozen aggregate-only set")
        if feasibility.get("proceeded") is not True:
            failures.append("FEASIBLE artifact does not record proceeded true")
        if feasibility.get("missing_combinations") != []:
            failures.append("missing-combination detail is not the pinned empty list")
        reasons = feasibility.get("exclusion_reasons")
        if not isinstance(reasons, list) or any(
            set(item) != {"reason", "count"} if isinstance(item, dict) else True for item in reasons
        ):
            failures.append("exclusion reasons are not count-only objects")

    census = artifact.get("census")
    if not isinstance(census, dict):
        failures.append("census block is not an object")
    else:
        if set(census) != EXPECTED_CENSUS_KEYS:
            failures.append("census block key set is not the frozen aggregate-only set")
        exclusions = census.get("exclusions")
        if not isinstance(exclusions, dict) or set(exclusions) != {"total", "reasons"}:
            failures.append("census exclusions key set is not aggregate-only")
        coverage = census.get("coverage")
        if not isinstance(coverage, dict) or set(coverage) != {
            "missing_combinations",
            "powered_sample_clusters",
        }:
            failures.append("census coverage key set is not aggregate-only")
        duplicates = census.get("duplicates")
        if not isinstance(duplicates, dict) or set(duplicates) != {"excluded"}:
            failures.append("census duplicates key set is not aggregate-only")
        reasons = exclusions.get("reasons") if isinstance(exclusions, dict) else None
        if reasons != {
            "actions_not_nonempty_list": 108,
            "no_nonempty_assistant_tool_calls": 20,
        }:
            failures.append(
                "aggregate exclusion reason counts differ from the pinned stage-0 values"
            )

    sources = artifact.get("sources")
    if not isinstance(sources, dict):
        failures.append("sources block is not an object")
    else:
        if set(sources) != {"commit", "files", "license"}:
            failures.append("sources key set is not pins-only")
        if sources.get("commit") != "7362a1708d720a4d697d042f21fd8637ea144c3b":
            failures.append("sources commit is not the frozen tau-bench commit")
        files = sources.get("files")
        if not isinstance(files, list) or len(files) != 4:
            failures.append("sources.files is not exactly four entries")
        else:
            source_paths = {item.get("path") for item in files if isinstance(item, dict)}
            if source_paths != EXPECTED_SOURCE_FILES:
                failures.append("sources.files does not name exactly the four pinned assets")
            for item in files:
                if not isinstance(item, dict) or set(item) != {
                    "path",
                    "bytes",
                    "sha256",
                    "git_blob_sha1",
                }:
                    failures.append("a source file entry is not pins-only")
        license_pin = sources.get("license")
        if not isinstance(license_pin, dict) or set(license_pin) != {"bytes", "sha256"}:
            failures.append("license source entry is not pins-only")

    hashes = artifact.get("construction_hashes")
    if not isinstance(hashes, dict) or set(hashes) != {
        "cluster_order_sha256",
        "pair_selection_sha256",
        "pairselect_order_sha256",
    }:
        failures.append("construction hashes are not exactly the three composite digests")
    elif any(
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
        for value in hashes.values()
    ):
        failures.append("a construction hash is not lowercase hex SHA-256 text")

    failures.extend(_scan_forbidden_rows(artifact))
    return failures


def validate_surface(root: Path) -> dict[str, Any]:
    """Validate the frozen read-only surface under `root` without writing to it."""

    root = root.resolve()
    failures: list[str] = []
    for relative, expected in PINNED_SHA256.items():
        path = root / relative
        if not path.exists():
            failures.append(f"missing pinned read-only file: {relative}")
        elif path.is_symlink() or not path.is_file():
            failures.append(f"pinned read-only path is not a regular file: {relative}")
        else:
            got = sha256_file(path)
            if got != expected:
                failures.append(f"pinned bytes differ for {relative}: sha256 {got}")

    evidence_dir = root / "evidence/external16"
    if evidence_dir.exists():
        actual_files: list[str] = []
        if evidence_dir.is_symlink() or not evidence_dir.is_dir():
            failures.append("evidence/external16 is not a regular directory")
        else:
            for path in sorted(evidence_dir.rglob("*")):
                relative = path.relative_to(evidence_dir).as_posix()
                if path.is_symlink() or not path.is_file():
                    failures.append(f"foreign non-file entry in evidence/external16: {relative}")
                else:
                    actual_files.append(relative)
            if actual_files != EXPECTED_EVIDENCE_FILES:
                failures.append(
                    "evidence/external16 does not contain exactly SOURCES.json and FEASIBILITY.json"
                )
    else:
        failures.append("missing evidence/external16 directory")

    final_card = root / FINAL_CARD_PATH
    if final_card.exists() or final_card.is_symlink():
        failures.append(
            "EXTERNAL16_CARD.json exists; no final protocol-1.6 measurement is admitted"
        )

    artifact_path = root / FEASIBILITY_PATH
    if artifact_path.is_file() and not artifact_path.is_symlink():
        try:
            artifact = strict_json_object(artifact_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            failures.append(f"feasibility artifact is unreadable strict JSON: {exc}")
        else:
            failures.extend(validate_feasibility_shape(artifact))

    if failures:
        raise ReadOnlyValidationError(failures)
    return {
        "external16": "read-only",
        "verdict": "FEASIBLE",
        "measurement_evidence": False,
        "final_card": False,
        "cache_opened": False,
        "network": False,
        "inference": False,
        "writes": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    try:
        summary = validate_surface(args.root)
    except ReadOnlyValidationError as exc:
        print(
            json.dumps(
                {"error": "external16_read_only_validation_failed", "failures": exc.failures},
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
