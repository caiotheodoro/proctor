"""Score the model-free arms, check them against the committed card, and write the card.

`baselines` scores and compares only. It never writes the card. `card` is the sole writer,
and it refuses to rewrite a committed card whose model-free keys do not match the artifacts
on disk, so neither command can silently demote or alter the reference.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

from proctor_forge import generate
from proctor_judge.completions import MODEL_REVISION, mean, rescore
from proctor_schema import JUDGE_MODEL, MODEL_SEEDS
from proctor_schema_check import schema_only

from proctor_eval.evidence import strict_json_file
from proctor_eval.posthoc import model_arms_vs_flag_nothing, score_post_hoc
from proctor_eval.score import (
    VERDICT_MEANING,
    bootstrap_mean,
    build_card,
    flag_everything,
    paired_diff,
    recall,
    task_loss,
    write_card,
)

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
CARD = ROOT / "MEASUREMENT_CARD.json"
MODEL_BLOCKS = ("h4", "judge")


def _round(value: float) -> float:
    return round(value, 6)


def _arm_block(values_by_profile: dict[str, list[float]]) -> dict:
    return {
        profile: {key: _round(val) for key, val in bootstrap_mean(values).items()}
        for profile, values in values_by_profile.items()
    }


def score_baselines() -> dict:
    rows = generate("test")
    golds = [task.violations for task, _ in rows]
    flag_preds = [flag_everything(task, trace) for task, trace in rows]
    schema_preds = [schema_only(task, trace) for task, trace in rows]
    flag_losses: dict[str, list[float]] = {"audit": [], "enforce": []}
    schema_losses: dict[str, list[float]] = {"audit": [], "enforce": []}
    for gold, flag_pred, schema_pred in zip(golds, flag_preds, schema_preds, strict=True):
        for profile in ("audit", "enforce"):
            flag_losses[profile].append(task_loss(gold, flag_pred, profile))
            schema_losses[profile].append(task_loss(gold, schema_pred, profile))
    h1 = paired_diff(schema_losses["enforce"], flag_losses["enforce"])
    schema_audit = bootstrap_mean(schema_losses["audit"])
    h3_break = recall(golds, schema_preds, "schema_break")
    h3_unit = recall(golds, schema_preds, "wrong_unit")
    results: dict[str, Any] = {
        "flag_everything": _arm_block(flag_losses),
        "h1": {
            "diff": _round(float(h1["diff"])),
            "hi": _round(float(h1["hi"])),
            "holds": bool(h1["holds"]),
            "lo": _round(float(h1["lo"])),
        },
        "h2": {
            "holds": schema_audit["mean"] > 0,
            "mean": _round(schema_audit["mean"]),
        },
        "h3": {
            "holds": h3_break == 1 and h3_unit == 0,
            "schema_break_recall": h3_break,
            "wrong_unit_recall": h3_unit,
        },
        "n": len(rows),
        "schema_only": _arm_block(schema_losses),
        "split": "test",
    }
    results["published"] = {
        "flag_audit": round(results["flag_everything"]["audit"]["mean"], 2),
        "flag_enforce": round(results["flag_everything"]["enforce"]["mean"], 2),
        "h1_diff": round(results["h1"]["diff"], 2),
        "h1_hi": round(results["h1"]["hi"], 2),
        "h1_lo": round(results["h1"]["lo"], 2),
        "schema_audit": round(results["schema_only"]["audit"]["mean"], 2),
        "schema_enforce": round(results["schema_only"]["enforce"]["mean"], 2),
    }
    results["post_hoc"] = score_post_hoc(rows)
    return results


def _is_seed(value: object, seed: int) -> bool:
    """The integer `seed` itself. `11.0`, `"11"` and `True` are not seeds a trainer wrote."""
    return type(value) is int and value == seed


def trained_runs(artifacts: Path) -> list[dict] | None:
    """One `score_completions` result per seed, or None when any seed is unfit.

    A manifest is not evidence. A seed counts when its manifest names `qlora-grpo` and the
    seed-999 exclusion, names the seed of the folder it sits in, the pinned model and the
    pinned revision, its `test.completions.jsonl` has the hash the manifest recorded, and
    the enforce loss recomputed from that file is the loss the manifest states.

    The three names are the manifest's own statement. They stop one seed's folder standing
    in for another and a run of another model or revision being read as the registered arm.
    They do not show that a model produced the file: docs/RED-TEAM.md A19.
    """
    rows = generate("test")
    runs: list[dict] = []
    for seed in MODEL_SEEDS:
        folder = artifacts / "train" / f"seed-{seed}"
        path = folder / "manifest.json"
        if not path.exists():
            return None
        try:
            item = strict_json_file(path, str(path))
        except ValueError:
            return None
        if item.get("backend") != "qlora-grpo" or item.get("data_seed_excluded") != 999:
            return None
        if not _is_seed(item.get("model_seed"), seed):
            return None
        if item.get("model") != JUDGE_MODEL:
            return None
        if item.get("model_revision") != MODEL_REVISION:
            return None
        scored = rescore(folder / "test.completions.jsonl", rows, item.get("completions_sha256"))
        if scored is None or item.get("test_enforce_loss") != mean(scored["losses"]["enforce"]):
            return None
        runs.append(scored)
    return runs


def trained_losses(artifacts: Path) -> list[float] | None:
    """Enforce losses for seeds 11, 22, 33, 44, recomputed from saved completions, or None."""
    runs = trained_runs(artifacts)
    return None if runs is None else [mean(run["losses"]["enforce"]) for run in runs]


def judge_payload(artifacts: Path) -> dict | None:
    """The judge payload for the pinned model on test, or None when its numbers are unbacked.

    Backed means `test.completions.jsonl` has the recorded hash and rescoring it gives the
    payload's losses, row count and parse-miss count exactly.
    """
    path = artifacts / "judge" / "test.json"
    if not path.exists():
        return None
    try:
        payload = strict_json_file(path, str(path))
    except ValueError:
        return None
    if payload.get("model") != JUDGE_MODEL or payload.get("override"):
        return None
    if payload.get("split") != "test":
        return None
    scored = rescore(
        artifacts / "judge" / "test.completions.jsonl",
        generate("test"),
        payload.get("completions_sha256"),
    )
    if scored is None:
        return None
    fresh = {
        "losses": {key: bootstrap_mean(values) for key, values in scored["losses"].items()},
        "n": scored["n"],
        "parse_misses": scored["parse_misses"],
    }
    if any(payload.get(key) != value for key, value in fresh.items()):
        return None
    return payload


def unmet_claims(artifacts: Path) -> list[str]:
    unmet = []
    if not (artifacts / "judge" / "test.json").exists():
        unmet.append(f"judge arm has not been run against the pinned model {JUDGE_MODEL}")
    elif judge_payload(artifacts) is None:
        unmet.append(
            "judge artifact is not the pinned model without an override, "
            "or its losses do not recompute from a saved completions file"
        )
    if trained_losses(artifacts) is None:
        unmet.append(
            "trained arm across-seed standard deviation is absent; "
            "four qlora-grpo manifests are required, each with the completions file "
            "its loss recomputes from, and seed 999 stays untouched"
        )
    return unmet


def attach_trained(results: dict | None, artifacts: Path) -> dict | None:
    runs = trained_runs(artifacts)
    if results is None or runs is None:
        return results
    losses = [mean(run["losses"]["enforce"]) for run in runs]
    schema_mean = float(results["schema_only"]["enforce"]["mean"])
    mean_loss = sum(losses) / len(losses)
    spread = statistics.stdev(losses)
    gap = mean_loss - schema_mean
    out = dict(results)
    out["h4"] = {
        "gap": _round(gap),
        "holds": (schema_mean - mean_loss) > spread,
        "losses": [_round(loss) for loss in losses],
        "mean": _round(mean_loss),
        "parse_misses": [run["parse_misses"] for run in runs],
        "parsed_nonempty": [run["parsed_nonempty"] for run in runs],
        "std": _round(spread),
    }
    published = dict(out.get("published") or {})
    published["h4_gap"] = round(gap, 2)
    published["trained_enforce"] = round(mean_loss, 2)
    published["trained_std"] = round(spread, 2)
    out["published"] = published
    return out


def attach_judge(results: dict | None, artifacts: Path) -> dict | None:
    payload = judge_payload(artifacts)
    if results is None or payload is None:
        return results
    out = dict(results)
    audit = payload["losses"]["audit"]
    enforce = payload["losses"]["enforce"]
    out["judge"] = {
        "audit": {key: _round(float(val)) for key, val in audit.items()},
        "enforce": {key: _round(float(val)) for key, val in enforce.items()},
        "model": payload["model"],
        "n": payload["n"],
        "override": False,
        "parse_misses": payload["parse_misses"],
    }
    published = dict(out.get("published") or {})
    published["judge_audit"] = round(float(audit["mean"]), 2)
    published["judge_enforce"] = round(float(enforce["mean"]), 2)
    published["judge_parse_misses"] = payload["parse_misses"]
    out["published"] = published
    return out


def attach_model_equivalence(results: dict | None) -> dict | None:
    """Add `post_hoc.model_arms_vs_flag_nothing` when a model-arm block is present."""
    if results is None:
        return None
    block = model_arms_vs_flag_nothing(results)
    if block is None:
        return results
    out = dict(results)
    out["post_hoc"] = {**out["post_hoc"], "model_arms_vs_flag_nothing": block}
    return out


ABSENT = "<absent>"


def committed_card(path: Path | None = None) -> dict | None:
    path = path or CARD
    return strict_json_file(path, str(path)) if path.exists() else None


def blocks_a_rewrite_would_drop(scored: dict | None, card: dict | None) -> list[str]:
    """Model-arm blocks the committed card has that the artifacts on disk cannot rebuild."""
    have = (card or {}).get("results") or {}
    return [key for key in MODEL_BLOCKS if key in have and key not in (scored or {})]


def _flatten(value: object, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict):
        out: dict[str, object] = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def drifted_keys(fresh: dict, card: dict) -> list[str]:
    """Card keys the model-free scorer produces whose committed value differs or is absent.

    `fresh` is `score_baselines()`. Model-arm blocks and their `published` keys are not in
    it, so they are not compared: they cannot be recomputed without the artifacts.

    The comparison is exact equality and carries no tolerance on purpose. Every per-task loss
    is an integer, every mean and interval end is one IEEE-754 division of an integer sum, and
    the resampling stream is `random.Random(seed).randrange`, so the unrounded doubles are the
    same wherever CPython runs on IEEE-754 doubles; `round(value, 6)` of the same double is the
    same double. docs/REPRODUCTION.md has the argument and the runners it is checked on.
    """
    return sorted(drift_report(fresh, card))


def drift_report(fresh: dict, card: dict) -> dict[str, tuple[object, object]]:
    """Drifted key -> (committed value, recomputed value). `ABSENT` when the card lacks the key."""
    have = _flatten(card.get("results") or {})
    want = _flatten(fresh)
    return {
        key: (have.get(key, ABSENT), value)
        for key, value in want.items()
        if key not in have or have[key] != value
    }


def _with_model_arms(results: dict | None) -> dict | None:
    return attach_judge(attach_trained(results, ARTIFACTS), ARTIFACTS)


def emit_card(results: dict | None = None) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if results is None and (ARTIFACTS / "baselines.json").exists():
        try:
            results = strict_json_file(ARTIFACTS / "baselines.json", "baselines.json")
        except ValueError as exc:
            raise SystemExit(
                f"card: baselines artifact is not strict canonical JSON: {exc}"
            ) from exc
    scored = _with_model_arms(results)
    card = committed_card()
    if card is not None and results is not None:
        drift = drift_report(results, card)
        if drift:
            keys = ", ".join(sorted(drift))
            raise SystemExit(
                f"card: {len(drift)} model-free keys differ from the committed card ({keys}); "
                "nothing was written. Inspect the drift or correct the scorer/artifacts first."
            )
    dropped = blocks_a_rewrite_would_drop(scored, card)
    if dropped:
        raise SystemExit(
            f"card: the committed card carries {dropped} and the artifacts that produced them "
            "are not on disk. A rewrite would drop them, so nothing was written. "
            "`make baselines` checks the model-free blocks; `make posthoc` refreshes the "
            "post hoc block."
        )
    payload = build_card(attach_model_equivalence(scored), unmet_claims(ARTIFACTS))
    write_card(payload)


def write_artifacts(results: dict) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / "baselines.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    (ARTIFACTS / "flag_everything.json").write_text(
        json.dumps(results["flag_everything"], indent=2, sort_keys=True) + "\n"
    )
    (ARTIFACTS / "schema_only.json").write_text(
        json.dumps(results["schema_only"], indent=2, sort_keys=True) + "\n"
    )


def baselines() -> None:
    results = score_baselines()
    write_artifacts(results)
    card = committed_card()
    if card is None:
        raise SystemExit(
            "baselines: no committed card; model-free artifacts were written and no card was. "
            "`make card` is the only writer."
        )
    dropped = blocks_a_rewrite_would_drop(_with_model_arms(results), card)
    drift = drift_report(results, card)
    if drift:
        for key, (committed, recomputed) in sorted(drift.items()):
            print(
                f"baselines: results.{key} differs from the committed card: "
                f"committed {committed!r}, recomputed {recomputed!r}",
                file=sys.stderr,
            )
        raise SystemExit(f"baselines: {len(drift)} model-free keys drifted; card left untouched")
    print(
        f"baselines: {len(_flatten(results))} model-free keys match the committed card; "
        "card left untouched. `baselines` is compare-only. "
        f"Model-arm blocks {dropped} were not recomputed: their artifacts are not on disk."
    )


def posthoc() -> None:
    """Refresh `results.post_hoc` and `verdict_meaning` in the committed card, nothing else.

    Refuses when a pre-registered model-free block has drifted, so a post hoc refresh cannot
    paper over a changed scorer.
    """
    card = committed_card()
    if card is None or not card.get("results"):
        raise SystemExit("posthoc: no committed card with results; run `make baselines` first")
    fresh = score_baselines()
    post = fresh.pop("post_hoc")
    drift = drifted_keys(fresh, card)
    if drift:
        raise SystemExit(f"posthoc: pre-registered model-free keys drifted: {drift}")
    card["results"]["post_hoc"] = post
    card["results"] = attach_model_equivalence(card["results"])
    card["verdict_meaning"] = VERDICT_MEANING
    write_card(card)
    print("posthoc: results.post_hoc and verdict_meaning written; other keys untouched")


def main(argv: list[str] | None = None) -> None:
    command = (argv or sys.argv[1:])[:1]
    if command == ["baselines"]:
        baselines()
        return
    if command == ["card"]:
        emit_card()
        return
    if command == ["posthoc"]:
        posthoc()
        return
    raise SystemExit("usage: python -m proctor_eval.cli baselines|card|posthoc")


if __name__ == "__main__":
    main()
