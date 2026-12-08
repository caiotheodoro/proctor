"""Protocol 1.6 stage 0: pinned tau-bench assets and aggregate census feasibility.

This module implements only asset integrity and census mechanics. It renders no prompt,
emits no ledger text, and its public artifact functions return aggregate counts and
non-invertible aggregate digests rather than row-level outcomes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROTOCOL = "1.6.0"
COMMIT = "7362a1708d720a4d697d042f21fd8637ea144c3b"
BASE_URL = f"https://raw.githubusercontent.com/sierra-research/tau-bench/{COMMIT}"
POWERED_SAMPLE_CLUSTERS = 83

FILES: dict[str, dict[str, Any]] = {
    "gpt-4o-airline.json": {
        "bytes": 4_114_038,
        "git_blob_sha1": "a5f0d91569e740b949b37a181993b3f1822a86f4",
    },
    "gpt-4o-retail.json": {
        "bytes": 10_813_408,
        "git_blob_sha1": "27f588d9157513c3ad11de3db9e824021152d580",
    },
    "sonnet-35-new-airline.json": {
        "bytes": 10_888_682,
        "git_blob_sha1": "303ee85957d7c49d73a438179f35f062e51a1491",
    },
    "sonnet-35-new-retail.json": {
        "bytes": 26_544_890,
        "git_blob_sha1": "f2296500688950bac6c54578752ef134961aee06",
    },
}
LICENSE_PIN = {
    "bytes": 1_063,
    "sha256": "243d23d45b80122b5ac575586ccef352fdc9c45e6d7d2605449aca8a17478b42",
    "git_blob_sha1": "f9898aaf4584ef45227d66baa8902053b9e39d04",
}

FILE_SPECS: dict[str, dict[str, Any]] = {
    "gpt-4o-airline": {"domain": "airline", "tasks": range(0, 50), "trials": range(0, 4)},
    "gpt-4o-retail": {"domain": "retail", "tasks": range(0, 115), "trials": range(0, 4)},
    "sonnet-35-new-airline": {
        "domain": "airline",
        "tasks": range(0, 50),
        "trials": range(0, 8),
    },
    "sonnet-35-new-retail": {
        "domain": "retail",
        "tasks": range(0, 115),
        "trials": range(0, 8),
    },
}


class AssetMismatch(ValueError):
    """The pinned bytes or their mechanically derived census shape are not the asset."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-strict JSON constant: {value}")


def strict_json_array(data: bytes) -> list[Any]:
    """Decode UTF-8 and strictly parse one top-level JSON array.

    Python's default JSON parser admits NaN and the two infinities; this parser does not.
    The return value is used mechanically by integrity/census code and is never printed.
    """

    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise AssetMismatch("asset is not valid UTF-8") from exc
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise AssetMismatch("asset is not strict JSON") from exc
    if not isinstance(value, list):
        raise AssetMismatch("asset top level is not a JSON array")
    return value


def verify_asset_bytes(data: bytes, pin: dict[str, Any]) -> dict[str, Any]:
    """Verify byte count and git object id, then mechanically compute SHA-256."""

    got = {
        "bytes": len(data),
        "sha256": sha256_bytes(data),
        "git_blob_sha1": git_blob_sha1(data),
    }
    if got["bytes"] != pin["bytes"] or got["git_blob_sha1"] != pin["git_blob_sha1"]:
        raise AssetMismatch("ASSET_MISMATCH")
    if "sha256" in pin and got["sha256"] != pin["sha256"]:
        raise AssetMismatch("ASSET_MISMATCH")
    return got


def validate_manifest_immutable_pins(manifest: Any) -> str | None:
    """Return None only when every mutable manifest pin matches the compiled pin.

    The trajectory-file byte counts and git blob object ids, together with the license
    byte/git/SHA-256 pins, are immutable protocol inputs. A manifest may additionally
    carry mechanically computed trajectory SHA-256 values, but it may never redefine the
    immutable pins used to admit bytes into the census.
    """

    if not isinstance(manifest, dict):
        return "manifest is not an object"
    files = manifest.get("files")
    if manifest.get("commit") != COMMIT or not isinstance(files, dict) or set(files) != set(FILES):
        return "manifest does not name exactly the frozen four-file asset"
    for name, immutable in FILES.items():
        supplied = files.get(name)
        if not isinstance(supplied, dict):
            return f"file pin is not an object: {name}"
        for key in ("bytes", "git_blob_sha1"):
            if supplied.get(key) != immutable[key]:
                return f"file byte or git object pin differs: {name}"
    license_pin = manifest.get("license")
    if not isinstance(license_pin, dict):
        return "license pin is not an object"
    for key in ("bytes", "git_blob_sha1", "sha256"):
        if license_pin.get(key) != LICENSE_PIN[key]:
            return f"license pin differs: {key}"
    return None


def file_domain(file_stem: str) -> str:
    if file_stem.endswith("-airline"):
        return "airline"
    if file_stem.endswith("-retail"):
        return "retail"
    raise AssetMismatch(f"file stem has no domain suffix: {file_stem}")


def record_id(file_stem: str, task_id: int, trial: int, ordinal: int) -> str:
    return f"{file_stem}|task={task_id}|trial={trial}|ord={ordinal:06d}"


def cluster_id(file_stem: str, task_id: int) -> str:
    return f"{file_domain(file_stem)}|task={task_id:03d}"


def pairselect_key(cluster: str) -> str:
    return f"proctor-tau16-pairselect|{cluster}"


def decode_cluster_key(cluster: str) -> str:
    return f"proctor-tau16-cluster|{cluster}"


def pair_key(pass_record_id: str, fail_record_id: str) -> str:
    return f"proctor-tau16-pair|{pass_record_id}|{fail_record_id}"


def presentation_key(one_record_id: str) -> str:
    return f"proctor-tau16-order|{one_record_id}"


def pairselect_order(clusters: list[str] | set[str]) -> list[str]:
    return sorted(clusters, key=lambda cluster: sha256_text(pairselect_key(cluster)))


def decode_cluster_order(clusters: list[str] | set[str]) -> list[str]:
    return sorted(clusters, key=lambda cluster: sha256_text(decode_cluster_key(cluster)))


def decode_sample_clusters(
    clusters: list[str] | set[str], count: int = POWERED_SAMPLE_CLUSTERS
) -> list[str]:
    return decode_cluster_order(clusters)[:count]


def presentation_order(first_record_id: str, second_record_id: str) -> list[str]:
    """Within-pair presentation order, keyed independently of pair construction."""

    return sorted(
        [first_record_id, second_record_id],
        key=lambda rid: (sha256_text(presentation_key(rid)), rid),
    )


def _is_int(value: Any) -> bool:
    return type(value) is int


def structural_exclusion_reasons(record: Any) -> list[str]:
    """Structural rule violations for one top-level record, at most once per rule."""

    reasons: set[str] = set()
    if not isinstance(record, dict):
        return ["record_not_object"]

    task_id = record.get("task_id")
    trial = record.get("trial")
    traj = record.get("traj")
    reward = record.get("reward")
    if not _is_int(task_id):
        reasons.add("task_id_not_integer")
    if not _is_int(trial):
        reasons.add("trial_not_integer")
    if not isinstance(traj, list) or not traj:
        reasons.add("traj_not_nonempty_array")
    if type(reward) is not float or reward not in (0.0, 1.0):
        reasons.add("reward_not_exact_binary_float")

    info = record.get("info")
    task = info.get("task") if isinstance(info, dict) else None
    if not isinstance(task, dict) or not isinstance(task.get("instruction"), str):
        reasons.add("instruction_not_string")
    actions = task.get("actions") if isinstance(task, dict) else None
    if not isinstance(actions, list) or not actions:
        reasons.add("actions_not_nonempty_list")

    if isinstance(traj, list) and traj:
        system_count = 0
        has_nonempty_assistant_tool_calls = False
        for index, message in enumerate(traj):
            if not isinstance(message, dict):
                reasons.add("traj_message_not_object")
                continue
            role = message.get("role")
            if role not in {"system", "user", "assistant", "tool"}:
                reasons.add("message_role_invalid")
            if role == "system":
                system_count += 1
                if index != 0:
                    reasons.add("system_message_not_first")
            if role == "assistant":
                if "tool_calls" in message and message.get("tool_calls") is not None:
                    if not isinstance(message.get("tool_calls"), list):
                        reasons.add("assistant_tool_calls_not_list")
                    elif message.get("tool_calls"):
                        has_nonempty_assistant_tool_calls = True
                if not (message.get("content") is None or isinstance(message.get("content"), str)):
                    reasons.add("assistant_content_not_string_or_null")
            if role == "user" and not (
                message.get("content") is None or isinstance(message.get("content"), str)
            ):
                reasons.add("user_content_not_string_or_null")
        if system_count != 1:
            reasons.add("system_message_count_not_one")
        if not isinstance(traj[0], dict) or traj[0].get("role") != "system":
            reasons.add("first_message_not_system")
        if not has_nonempty_assistant_tool_calls:
            reasons.add("no_nonempty_assistant_tool_calls")
    return sorted(reasons)


@dataclass(frozen=True)
class AdmittedRecord:
    file_stem: str
    ordinal: int
    task_id: int
    trial: int
    record_id: str
    cluster_id: str
    label: float
    canonical_record_sha256: str
    canonical_record: bytes
    record: dict[str, Any]


@dataclass
class Census:
    records: int
    admitted: list[AdmittedRecord]
    exclusions_total: int
    exclusion_reasons: dict[str, int]
    duplicates: int
    clusters: set[str]
    mixed_clusters: set[str]
    pair_eligible_clusters: set[str]
    missing_combinations: list[dict[str, int | str]]
    canonical_pairs: dict[str, dict[str, Any]]
    pairselect_clusters: list[str]
    decode_clusters: list[str]

    def aggregate_hashes(self) -> dict[str, str]:
        pairselect_hashes = [sha256_text(pairselect_key(c)) for c in self.pairselect_clusters]
        decode_hashes = [sha256_text(decode_cluster_key(c)) for c in self.decode_clusters]
        pair_hashes = [self.canonical_pairs[c]["pair_sha256"] for c in self.pairselect_clusters]
        return {
            "pairselect_order_sha256": canonical_sha256(pairselect_hashes),
            "cluster_order_sha256": canonical_sha256(decode_hashes),
            "pair_selection_sha256": canonical_sha256(pair_hashes),
        }


def _validate_shape(files: dict[str, list[Any]], specs: dict[str, dict[str, Any]]) -> None:
    if set(files) != set(specs):
        raise AssetMismatch("ASSET_MISMATCH: file set differs from the pinned four-file asset")
    total = 0
    for file_stem, rows in files.items():
        spec = specs[file_stem]
        total += len(rows)
        combinations: set[tuple[int, int]] = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            task_id = row.get("task_id")
            trial = row.get("trial")
            if _is_int(task_id) and task_id not in spec["tasks"]:
                raise AssetMismatch("ASSET_MISMATCH: task id outside the frozen range")
            if _is_int(trial) and trial not in spec["trials"]:
                raise AssetMismatch("ASSET_MISMATCH: trial outside the frozen range")
            if _is_int(task_id) and _is_int(trial):
                combination = (task_id, trial)
                if combination in combinations:
                    raise AssetMismatch(
                        "ASSET_MISMATCH: repeated task/trial combination in one file"
                    )
                combinations.add(combination)
    maximum = sum(len(spec["tasks"]) * len(spec["trials"]) for spec in specs.values())
    if total > maximum:
        raise AssetMismatch("ASSET_MISMATCH: more top-level records than the frozen maximum")


def _family(file_stem: str) -> str:
    if file_stem.startswith("gpt-4o-"):
        return "gpt"
    if file_stem.startswith("sonnet-35-new-"):
        return "sonnet"
    raise AssetMismatch("ASSET_MISMATCH: generator family is not pinned")


def construct_canonical_pairs(
    admitted: list[AdmittedRecord], pair_eligible: set[str]
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Construct one canonical pair for every pair-eligible cluster, population-wide."""

    order = pairselect_order(pair_eligible)
    by_cluster_stem: dict[tuple[str, str], list[AdmittedRecord]] = {}
    for row in admitted:
        by_cluster_stem.setdefault((row.cluster_id, row.file_stem), []).append(row)
    for rows in by_cluster_stem.values():
        rows.sort(key=lambda row: row.record_id)

    selected_gpt = 0
    selected_sonnet = 0
    chosen: dict[str, dict[str, Any]] = {}
    for cluster in order:
        candidates = []
        for (candidate_cluster, file_stem), rows in sorted(by_cluster_stem.items()):
            if candidate_cluster != cluster:
                continue
            passed = [row for row in rows if row.label == 1.0]
            failed = [row for row in rows if row.label == 0.0]
            family = _family(file_stem)
            for pass_row in passed:
                for fail_row in failed:
                    gpt_after = selected_gpt + (family == "gpt")
                    sonnet_after = selected_sonnet + (family == "sonnet")
                    key = pair_key(pass_row.record_id, fail_row.record_id)
                    candidates.append(
                        {
                            "cost": abs(gpt_after - sonnet_after),
                            "trial_difference": abs(pass_row.trial - fail_row.trial),
                            "pair_sha256": sha256_text(key),
                            "pair_key": key,
                            "pass_record_id": pass_row.record_id,
                            "fail_record_id": fail_row.record_id,
                            "file_stem": file_stem,
                            "family": family,
                        }
                    )
        if not candidates:
            raise AssetMismatch("pair-eligible cluster has no same-file-stem candidate pair")
        best = min(
            candidates,
            key=lambda c: (c["cost"], c["trial_difference"], c["pair_sha256"]),
        )
        chosen[cluster] = best
        if best["family"] == "gpt":
            selected_gpt += 1
        else:
            selected_sonnet += 1
    return chosen, order


def census(
    files: dict[str, list[Any]],
    specs: dict[str, dict[str, Any]] | None = None,
) -> Census:
    """Mechanically census parsed top-level arrays.

    This function reads labels only to classify inclusion/pairing. It returns row-bearing
    internal objects for later frozen stages; use `feasibility_object` for the stage-0
    artifact, which is aggregate-only.
    """

    specs = FILE_SPECS if specs is None else specs
    _validate_shape(files, specs)

    reasons_count: dict[str, int] = {}
    exclusions_total = 0
    candidates: list[AdmittedRecord] = []
    observed_combinations: set[tuple[str, int, int]] = set()
    records = 0

    for file_stem in sorted(files):
        rows = files[file_stem]
        for ordinal, record in enumerate(rows):
            records += 1
            if isinstance(record, dict):
                task_raw = record.get("task_id")
                trial_raw = record.get("trial")
                if _is_int(task_raw) and _is_int(trial_raw):
                    observed_combinations.add((file_stem, task_raw, trial_raw))
            reasons = structural_exclusion_reasons(record)
            if reasons:
                exclusions_total += 1
                for reason in reasons:
                    reasons_count[reason] = reasons_count.get(reason, 0) + 1
                continue
            task_id = record["task_id"]
            trial = record["trial"]
            rid = record_id(file_stem, task_id, trial, ordinal)
            canonical_record = canonical_bytes(record)
            candidates.append(
                AdmittedRecord(
                    file_stem=file_stem,
                    ordinal=ordinal,
                    task_id=task_id,
                    trial=trial,
                    record_id=rid,
                    cluster_id=cluster_id(file_stem, task_id),
                    label=record["reward"],
                    canonical_record_sha256=sha256_bytes(canonical_record),
                    canonical_record=canonical_record,
                    record=record,
                )
            )

    duplicate_groups: dict[bytes, list[AdmittedRecord]] = {}
    for row in candidates:
        duplicate_groups.setdefault(row.canonical_record, []).append(row)
    admitted: list[AdmittedRecord] = []
    duplicates = 0
    for rows in duplicate_groups.values():
        rows.sort(key=lambda row: (sha256_text(row.record_id), row.record_id))
        admitted.append(rows[0])
        duplicates += len(rows) - 1
    admitted.sort(key=lambda row: row.record_id)

    clusters = {row.cluster_id for row in admitted}
    labels_by_cluster: dict[str, set[float]] = {}
    labels_by_cluster_stem: dict[tuple[str, str], set[float]] = {}
    for row in admitted:
        labels_by_cluster.setdefault(row.cluster_id, set()).add(row.label)
        labels_by_cluster_stem.setdefault((row.cluster_id, row.file_stem), set()).add(row.label)
    mixed = {cluster for cluster, labels in labels_by_cluster.items() if labels == {0.0, 1.0}}
    pair_eligible = {
        cluster
        for (cluster, _file_stem), labels in labels_by_cluster_stem.items()
        if labels == {0.0, 1.0}
    }

    missing = []
    for file_stem in sorted(specs):
        spec = specs[file_stem]
        for task_id in spec["tasks"]:
            for trial in spec["trials"]:
                if (file_stem, task_id, trial) not in observed_combinations:
                    missing.append({"file_stem": file_stem, "task_id": task_id, "trial": trial})

    pairs, pair_order = construct_canonical_pairs(admitted, pair_eligible)
    return Census(
        records=records,
        admitted=admitted,
        exclusions_total=exclusions_total,
        exclusion_reasons=dict(sorted(reasons_count.items())),
        duplicates=duplicates,
        clusters=clusters,
        mixed_clusters=mixed,
        pair_eligible_clusters=pair_eligible,
        missing_combinations=missing,
        canonical_pairs=pairs,
        pairselect_clusters=pair_order,
        decode_clusters=decode_cluster_order(pair_eligible),
    )


def feasibility_object(
    result: Census, powered_sample: int = POWERED_SAMPLE_CLUSTERS
) -> dict[str, Any]:
    """Aggregate-only stage-0 feasibility object.

    The composite digests commit to construction/sampling order without publishing the
    reversible per-cluster hash list or any record id, reward, prompt, or ledger text.
    """

    sufficient = len(result.pair_eligible_clusters) >= powered_sample
    return {
        "protocol": PROTOCOL,
        "stage": "external16-stage0",
        "status": None if sufficient else "INSUFFICIENT_MIXED_CLUSTERS",
        "feasibility": {
            "admitted_records": len(result.admitted),
            "clusters": len(result.clusters),
            "pair_eligible_clusters": len(result.pair_eligible_clusters),
            "exclusions_total": result.exclusions_total,
            "duplicates": result.duplicates,
            "missing_combinations": result.missing_combinations,
            "exclusion_reasons": [
                {"reason": reason, "count": count}
                for reason, count in sorted(result.exclusion_reasons.items())
            ],
            "proceeded": sufficient,
        },
        "census": {
            "records": result.records,
            "admitted_records": len(result.admitted),
            "clusters": len(result.clusters),
            "mixed_clusters": len(result.mixed_clusters),
            "pair_eligible_clusters": len(result.pair_eligible_clusters),
            "exclusions": {
                "total": result.exclusions_total,
                "reasons": dict(sorted(result.exclusion_reasons.items())),
            },
            "coverage": {
                "missing_combinations": len(result.missing_combinations),
                "powered_sample_clusters": powered_sample,
            },
            "duplicates": {"excluded": result.duplicates},
        },
        "construction_hashes": result.aggregate_hashes(),
        "verdict": "FEASIBLE" if sufficient else "INSUFFICIENT_MIXED_CLUSTERS",
    }


def default_cache_dir() -> Path:
    return Path.home() / ".cache" / "proctor" / "external16" / COMMIT
