"""Session and evidence-provenance bounds shared by the external protocols."""

from __future__ import annotations

import datetime
import json
import re
from typing import Any

from proctor_eval.external14_spec import (
    LEGACY_SESSION_STARTS,
    MODEL_FILE,
    REGISTERED_DECODING,
)
from proctor_eval.external15_spec import (
    DECODING_METADATA_KEYS,
    EFFORT_REQUIRED_KEYS,
    HOST_REQUIRED_KEYS,
    LEGACY_ROUND26_EFFORT_KEYS,
    LEGACY_ROUND26_SESSION_KEYS,
    MODEL_LOAD_SESSION_KEYS,
    PREFIX_CACHE_METADATA,
    REGISTERED_RUNTIME,
    SESSION_REQUIRED_KEYS,
    UTC_Z_SECONDS_SHAPE,
)
from proctor_eval.external15_spec import (
    MODEL_FILE as MODEL_FILE15,
)
from proctor_eval.external15_spec import (
    REGISTERED_DECODING as REGISTERED_DECODING15,
)
from proctor_eval.strict_json import strict_json_value_equal


def _json_int(value: Any) -> int:
    if type(value) is not int:
        raise TypeError("not an exact JSON integer")
    return value


def _json_float(value: Any) -> float:
    if type(value) is not float:
        raise TypeError("not an exact JSON floating-point number")
    return value


def reconcile_sessions(
    task_ids: list[Any], logs: list[dict[str, Any]], arm: str, allow_legacy: bool = True
) -> dict[str, Any]:
    """Mechanical coverage of completion rows by closed session records.

    Sessions written before the corrective enforcement did not carry their start row. The two
    p13 legacy starts above are the already-disclosed checkpoint facts for registered VM
    evidence only; hosted evidence never inherits them. Any other session without a start
    index makes the accounting incomplete rather than being guessed.
    """
    covered: set[int] = set()
    unknown: list[int] = []
    overlapping: list[int] = []
    out_of_range: list[int] = []
    logged_tasks = 0
    for index, log in enumerate(logs):
        raw_count = log.get("tasks", 0)
        count = raw_count if type(raw_count) is int else 0
        logged_tasks += count
        start = log.get("start_task_index")
        if start is None and allow_legacy:
            start = LEGACY_SESSION_STARTS.get(arm, {}).get(index)
        if start is not None and type(start) is not int:
            start = None
        if start is None or start < 0:
            unknown.append(index)
            continue
        end = start + count
        if end > len(task_ids):
            out_of_range.append(index)
        interval = set(range(start, min(end, len(task_ids))))
        if covered & interval:
            overlapping.append(index)
        covered.update(interval)
    unlogged_positions = [index for index in range(len(task_ids)) if index not in covered]
    incomplete = bool(unknown or overlapping or out_of_range)
    if incomplete:
        status = "incomplete; a manifest must be refused"
    elif unlogged_positions:
        status = (
            "explicit; listed completion rows are outside closed sessions and excluded "
            "from effort sums"
        )
    else:
        status = "closed; every completion row is in a logged session"
    return {
        "completion_rows": len(task_ids),
        "overlapping_session_indices": overlapping,
        "out_of_range_session_indices": out_of_range,
        "session_tasks_logged": logged_tasks,
        "sessions": len(logs),
        "status": status,
        "unlogged_positions": [index + 1 for index in unlogged_positions],
        "unlogged_rows": len(unlogged_positions),
        "unlogged_task_ids": [task_ids[index] for index in unlogged_positions],
        "unknown_session_start_indices": unknown,
    }


def reconciliation_is_explicit(got: dict[str, Any]) -> bool:
    return not (
        got["unknown_session_start_indices"]
        or got["overlapping_session_indices"]
        or got["out_of_range_session_indices"]
    )


def _decoding_bound(decoding: dict[str, Any], threads: int) -> bool:
    want = dict(REGISTERED_DECODING, threads=threads)
    return all(strict_json_value_equal(decoding.get(key), value) for key, value in want.items())


def _effort_bound(
    effort: dict[str, Any], sessions: list[dict[str, Any]], recon: dict[str, Any]
) -> bool:
    try:
        int_effort_keys = ("completion_tokens", "prompt_tokens", "sessions", "unlogged_rows")
        float_effort_keys = ("cpu_seconds", "peak_rss_mb", "wall_seconds")
        if any(type(effort.get(key)) is not int for key in int_effort_keys):
            return False
        if any(type(effort.get(key)) is not float for key in float_effort_keys):
            return False
        return all(
            (
                effort.get("completion_tokens")
                == sum(_json_int(item["completion_tokens"]) for item in sessions),
                effort.get("cpu_seconds")
                == round(sum(_json_float(item["cpu_seconds"]) for item in sessions), 1),
                effort.get("peak_rss_mb")
                == max(_json_float(item["peak_rss_mb"]) for item in sessions),
                effort.get("prompt_tokens")
                == sum(_json_int(item["prompt_tokens"]) for item in sessions),
                effort.get("sessions") == len(sessions),
                effort.get("unlogged_rows") == recon["unlogged_rows"],
                effort.get("wall_seconds")
                == round(sum(_json_float(item["wall_seconds"]) for item in sessions), 1),
            )
        )
    except (KeyError, TypeError, ValueError):
        return False


def _session_provenance_bound(
    sessions: list[dict[str, Any]],
    arm: str,
    threads: int,
    task_ids: list[Any],
    allow_legacy: bool = True,
) -> bool:
    """Session metadata binding; only registered VM p13 may use the two legacy waivers."""
    legacy_missing = 2 if allow_legacy and arm == "ext14_qwen14b_q4_p13" else 0
    required = (
        "decoding",
        "end_task_index_exclusive",
        "first_task_id",
        "git_head_end",
        "git_head_start",
        "git_tree_dirty_end",
        "git_tree_dirty_start",
        "last_task_id",
        "model_file_sha256",
        "start_task_index",
    )
    for index, item in enumerate(sessions):
        if type(item.get("threads")) is not int or item.get("threads") != threads:
            return False
        if any(key not in item for key in required):
            if index < legacy_missing:
                continue
            return False
        if index < legacy_missing and "start_task_index" not in item:
            continue
        try:
            start = _json_int(item["start_task_index"])
            end = _json_int(item["end_task_index_exclusive"])
            count = _json_int(item.get("tasks", 0))
        except (KeyError, TypeError):
            return False
        decoding = item.get("decoding", {})
        if (
            end != start + count
            or item["model_file_sha256"] != MODEL_FILE["file_sha256"]
            or not isinstance(item["git_head_start"], str)
            or not isinstance(item["git_head_end"], str)
            or not isinstance(item["git_tree_dirty_start"], bool)
            or not isinstance(item["git_tree_dirty_end"], bool)
            or not _decoding_bound(decoding, threads)
        ):
            return False
        if count:
            if start >= len(task_ids) or end > len(task_ids):
                return False
            if (
                item["first_task_id"] != task_ids[start]
                or item["last_task_id"] != task_ids[end - 1]
            ):
                return False
        elif item["first_task_id"] is not None or item["last_task_id"] is not None:
            return False
    return True


# --- protocol 1.5 strict provenance -------------------------------------------------


def _sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _decoding_bound_p15(
    decoding: dict[str, Any],
    threads: int,
    schema_digest: str | None = None,
    metadata_required: bool = False,
    legacy_round26: bool = False,
) -> bool:
    if not isinstance(decoding, dict):
        return False
    want = dict(REGISTERED_DECODING15, threads=threads, n_threads_batch=threads)
    if legacy_round26:
        # The preserved round-26 bytes predate explicit batch-thread provenance. Only the
        # byte-pinned descriptive loader may use this compatibility mode; registered
        # admission always requires n_threads_batch.
        want.pop("n_threads_batch")
        if "n_threads_batch" in decoding:
            return False
    allowed = set(want) | DECODING_METADATA_KEYS
    if not set(decoding) <= allowed or not all(
        type(decoding.get(key)) is type(value) and decoding.get(key) == value
        for key, value in want.items()
    ):
        return False
    if metadata_required and not DECODING_METADATA_KEYS <= set(decoding):
        return False
    if "prefix_cache" in decoding and not strict_json_value_equal(
        decoding["prefix_cache"], PREFIX_CACHE_METADATA
    ):
        return False
    if "response_schema_sha256" in decoding:
        response_schema = decoding["response_schema_sha256"]
        if schema_digest is not None:
            if response_schema != schema_digest:
                return False
        elif not _sha256_hex(response_schema):
            return False
    return True


def _effort_bound_p15(
    effort: dict[str, Any], sessions: list[dict[str, Any]], legacy_round26: bool = False
) -> bool:
    if not isinstance(effort, dict):
        return False
    required = LEGACY_ROUND26_EFFORT_KEYS if legacy_round26 else EFFORT_REQUIRED_KEYS
    if set(effort) != required:
        return False
    if (
        effort.get("gpu") is not None
        or type(effort.get("usd")) is not int
        or effort.get("usd") != 0
    ):
        return False
    int_effort_keys = ("completion_tokens", "prompt_tokens", "sessions", "unlogged_rows")
    float_effort_keys = ["cpu_seconds", "peak_rss_mb", "wall_seconds"]
    if not legacy_round26:
        float_effort_keys.extend(["model_load_cpu_seconds", "model_load_wall_seconds"])
    if any(type(effort.get(key)) is not int for key in int_effort_keys):
        return False
    if any(type(effort.get(key)) is not float for key in float_effort_keys):
        return False
    try:
        arithmetic = [
            effort.get("completion_tokens")
            == sum(_json_int(item["completion_tokens"]) for item in sessions),
            effort.get("cpu_seconds")
            == round(sum(_json_float(item["cpu_seconds"]) for item in sessions), 1),
            effort.get("peak_rss_mb") == max(_json_float(item["peak_rss_mb"]) for item in sessions),
            effort.get("prompt_tokens")
            == sum(_json_int(item["prompt_tokens"]) for item in sessions),
            effort.get("sessions") == len(sessions),
            effort.get("unlogged_rows") == 0,
            effort.get("wall_seconds")
            == round(sum(_json_float(item["wall_seconds"]) for item in sessions), 1),
        ]
        if not legacy_round26:
            arithmetic.extend(
                [
                    effort.get("model_load_cpu_seconds")
                    == round(
                        sum(_json_float(item["model_load_cpu_seconds"]) for item in sessions), 1
                    ),
                    effort.get("model_load_wall_seconds")
                    == round(
                        sum(_json_float(item["model_load_wall_seconds"]) for item in sessions), 1
                    ),
                ]
            )
        return all(arithmetic)
    except (KeyError, TypeError, ValueError):
        return False


def session_time_order(item: dict[str, Any]) -> tuple[datetime.datetime, datetime.datetime] | None:
    """Canonical start/end datetimes for one session, or None when invalid."""
    if not isinstance(item, dict):
        return None
    started_at = utc_z_seconds(item.get("started_utc"))
    ended_at = utc_z_seconds(item.get("ended_utc"))
    if started_at is None or ended_at is None:
        return None
    try:
        count = item["tasks"]
    except KeyError:
        return None
    if type(count) is not int:
        return None
    if ended_at < started_at or (count and ended_at == started_at):
        return None
    return started_at, ended_at


def _session_provenance_bound_p15(
    sessions: list[dict[str, Any]],
    threads: int,
    task_ids: list[Any],
    frame_sha: dict[str, str],
    schema_digest: str | None = None,
    legacy_round26: bool = False,
) -> bool:
    strict_keys = SESSION_REQUIRED_KEYS | MODEL_LOAD_SESSION_KEYS
    required = set(LEGACY_ROUND26_SESSION_KEYS if legacy_round26 else strict_keys)
    for item in sessions:
        if not isinstance(item, dict) or set(item) != required:
            return False
        if (
            type(item.get("threads")) is not int
            or item.get("threads") != threads
            or item.get("frame_sha256") != frame_sha
        ):
            return False
        if item.get("model_file_sha256") != MODEL_FILE15["file_sha256"]:
            return False
        if not isinstance(item.get("host"), dict) or set(item["host"]) != HOST_REQUIRED_KEYS:
            return False
        try:
            start = item["start_task_index"]
            end = item["end_task_index_exclusive"]
            count = item["tasks"]
        except KeyError:
            return False
        if type(start) is not int or type(end) is not int or type(count) is not int:
            return False
        if start < 0 or start > len(task_ids) or count < 0 or end > len(task_ids):
            return False
        if session_time_order(item) is None:
            return False
        if (
            end != start + count
            or not isinstance(item["git_head_start"], str)
            or not isinstance(item["git_head_end"], str)
            or not isinstance(item["git_tree_dirty_start"], bool)
            or not isinstance(item["git_tree_dirty_end"], bool)
            or type(item["niceness"]) is not int
            or item["niceness"] != REGISTERED_RUNTIME["niceness"]
            or not strict_json_value_equal(item["runtime"], REGISTERED_RUNTIME)
            or not _decoding_bound_p15(
                item.get("decoding", {}),
                threads,
                schema_digest=schema_digest,
                legacy_round26=legacy_round26,
            )
        ):
            return False
        if not legacy_round26:
            for key in MODEL_LOAD_SESSION_KEYS:
                if not isinstance(item[key], int | float) or isinstance(item[key], bool):
                    return False
        if count:
            if start < 0 or start >= len(task_ids) or end > len(task_ids):
                return False
            if (
                item["first_task_id"] != task_ids[start]
                or item["last_task_id"] != task_ids[end - 1]
            ):
                return False
        elif item["first_task_id"] is not None or item["last_task_id"] is not None:
            return False
    if not sessions:
        return False
    hosts = {json.dumps(item["host"], sort_keys=True) for item in sessions}
    heads = {item["git_head_start"] for item in sessions} | {
        item["git_head_end"] for item in sessions
    }
    return (
        len(hosts) == 1
        and len(heads) == 1
        and all(not item["git_tree_dirty_start"] for item in sessions)
        and all(not item["git_tree_dirty_end"] for item in sessions)
    )


def utc_z_seconds(value: Any) -> datetime.datetime | None:
    """Parse exactly the fixed-width zero-padded UTC-second shape, never a near miss."""
    if not isinstance(value, str) or UTC_Z_SECONDS_SHAPE.fullmatch(value) is None:
        return None
    try:
        parsed = datetime.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    return parsed.replace(tzinfo=datetime.UTC)
