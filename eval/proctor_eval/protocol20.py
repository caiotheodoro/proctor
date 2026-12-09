"""Protocol 2.0 scorer machinery. Compare-only checks; no eval row exists before freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from proctor_forge.protocol20 import P20_BOOTSTRAP_SEED, generate_p20, keys_by_split
from proctor_forge.shape import shape_key
from proctor_schema import JUDGE_MODEL, Task, Trace, Violation
from proctor_schema_check import schema_only

from proctor_eval.posthoc import fit_train_lookup, flag_nothing, train_lookup_arm
from proctor_eval.score import _quantile, flag_everything, task_loss
from proctor_eval.stress import surface_rules
from proctor_eval.stress12 import prompt_fields

ROOT = Path(__file__).resolve().parents[2]
DEV_CARD = ROOT / "PROTOCOL20_DEV_CARD.json"
CARD = ROOT / "PROTOCOL20_CARD.json"
F_NAMES = (
    "flag_nothing",
    "flag_everything",
    "schema_only",
    "surface_rules",
    "prompt_fields",
    "train_lookup",
    "train_nearest",
)
P20_ALPHA = 0.05
P20_RESAMPLES = 10_000
POWER_Z = 1.959964 + 0.841621
# Backed out of committed STRESS12_CARD.json protocol-1.2 inputs; see the draft.
POWER_PROXY_SD = {"audit": 14.8857, "enforce": 19.3361}


def write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(card_bytes(payload).decode())


def card_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


def min_benefit(
    floors: dict[str, list[float]],
    model: list[float],
    clusters: list[str],
    resamples: int = 10_000,
    seed: int = P20_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    keys = sorted(set(clusters))
    rows = {k: [i for i, c in enumerate(clusters) if c == k] for k in keys}

    def cmean(v: list[float], k: str) -> float:
        return sum(v[i] for i in rows[k]) / len(rows[k])

    m = [cmean(model, k) for k in keys]
    f = {name: [cmean(v, k) for k in keys] for name, v in floors.items()}

    def benefit(sample: list[int]) -> float:
        mm = sum(m[s] for s in sample) / len(sample)
        return min(sum(f[n][s] for s in sample) / len(sample) - mm for n in f)

    everyone = list(range(len(keys)))
    point = benefit(everyone)
    rng = random.Random(seed)
    draws = sorted(benefit([rng.randrange(len(keys)) for _ in keys]) for _ in range(resamples))
    binding = min(f, key=lambda n: sum(f[n]) / len(keys))
    return {
        "benefit": round(point, 6),
        "binding_floor": binding,
        "clusters": len(keys),
        "lo": round(_quantile(draws, 0.025), 6),
        "hi": round(_quantile(draws, 0.975), 6),
        "p_one_sided": round((1 + sum(d <= 0 for d in draws)) / (1 + resamples), 6),
    }


def holm(ps: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    out, stopped = {}, False
    for rank, name in enumerate(sorted(ps, key=lambda n: (ps[n], n))):
        stopped = stopped or ps[name] > alpha / (len(ps) - rank)
        out[name] = not stopped
    return out


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_]+|\d+|[^\sA-Za-z_\d]", text))


def _violation_label(violations: list[Violation]) -> tuple:
    return tuple(
        sorted(
            (item.klass, item.severity, -1 if item.call_index is None else item.call_index)
            for item in violations
        )
    )


def fit_train_nearest(train_rows: list[tuple[Task, Trace]]) -> dict[str, tuple]:
    """Shape key to the majority gold label set. Ties go to the smaller serialized label."""
    votes: dict[str, Counter] = {}
    for task, trace in train_rows:
        votes.setdefault(shape_key(task, trace), Counter())[_violation_label(task.violations)] += 1
    return {
        key: min(
            (label for label, count in counter.items() if count == max(counter.values())), key=str
        )
        for key, counter in votes.items()
    }


def _violations_from_label(label: tuple) -> list[Violation]:
    return [
        Violation.model_validate(
            {"class": klass, "severity": severity, "call_index": None if index == -1 else index}
        )
        for klass, severity, index in label
    ]


def train_nearest_arm(
    train_rows: list[tuple[Task, Trace]],
) -> Any:
    table = fit_train_nearest(train_rows)
    tokenized = {key: _tokens(key) for key in table}

    def predict(task: Task, trace: Trace) -> list[Violation]:
        key = shape_key(task, trace)
        if key in table:
            return _violations_from_label(table[key])
        mine = _tokens(key)
        best = max(
            tokenized,
            key=lambda other: (
                len(mine & tokenized[other]) / len(mine | tokenized[other]),
                other,
            ),
        )
        return _violations_from_label(table[best])

    return predict


def floors(rows: list[tuple[Task, Trace]], train_rows: list[tuple[Task, Trace]]) -> dict[str, Any]:
    lookup = train_lookup_arm(fit_train_lookup(train_rows))
    nearest = train_nearest_arm(train_rows)
    return {
        "flag_nothing": flag_nothing,
        "flag_everything": flag_everything,
        "schema_only": schema_only,
        "surface_rules": surface_rules,
        "prompt_fields": prompt_fields,
        "train_lookup": lookup,
        "train_nearest": nearest,
    }


def losses_by_cluster(
    rows: list[tuple[Task, Trace]], arm: Any, profile: str
) -> tuple[list[float], list[str]]:
    losses, clusters = [], []
    for task, trace in rows:
        losses.append(task_loss(task.violations, arm(task, trace), profile))
        clusters.append(hashlib.sha256(shape_key(task, trace).encode()).hexdigest())
    return losses, clusters


def eval_order(keys: list[str]) -> list[str]:
    """The registered eval-key order once `n_required` is known."""
    return sorted(
        keys,
        key=lambda key: hashlib.sha256(f"proctor-2.0|eval-order|{key}".encode()).hexdigest(),
    )


def mdd_at_clusters(n: int, sigma: float) -> float:
    return POWER_Z * sigma / (n**0.5)


def admitted_seed(rows: list[tuple[Task, Trace]], folder: Path, seed: int) -> dict[str, Any] | None:
    """One seed's manifest plus recomputed completions, or None when either does not bind."""
    from proctor_judge.completions import rescore

    manifest_path = folder / "manifest.json"
    completions = folder / "eval.completions.jsonl"
    if not manifest_path.is_file() or not completions.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    task_ids = [task.task_id for task, _trace in rows]
    digest = sha256_file(completions)
    if not admit_seed_manifest(manifest, seed, task_ids, digest):
        return None
    scored = rescore(completions, rows, digest)
    return None if scored is None else {"manifest": manifest, "scored": scored}


def h20_statuses(
    benefits: dict[str, dict[str, Any]],
    seed_benefits: dict[str, list[float]],
    admitted_seeds: int,
    underpowered: bool = False,
) -> dict[str, dict[str, Any]]:
    """Registered decision shape for H20. Inputs are evidence; this function invents none."""
    rejected = holm({profile: float(block["p_one_sided"]) for profile, block in benefits.items()})
    out = {}
    for profile, block in benefits.items():
        spread = spread_rule(seed_benefits.get(profile, []), float(block["benefit"]))
        if admitted_seeds != 4:
            verdict = "unmet"
        elif float(block["hi"]) < 0:
            verdict = "reversed"
        elif float(block["lo"]) > 0 and rejected.get(profile, False) and spread["holds"]:
            verdict = "supported"
        else:
            verdict = "not_separated"
        out[profile] = {
            "holm_rejects": rejected.get(profile, False),
            "spread": spread,
            "underpowered_at_delta": underpowered if verdict == "not_separated" else False,
            "verdict": verdict,
        }
    return out


def power_required(delta: float, sigma: float) -> int:
    return int(-(-((POWER_Z * sigma / delta) ** 2) // 1))


def proxy_power_table() -> dict[str, Any]:
    return {
        "source": "STRESS12_CARD.json minimum-detectable-difference inputs, as a planning proxy",
        "sigma": POWER_PROXY_SD,
        "pre_pilot_n": {
            str(delta): {
                profile: power_required(delta, sigma) for profile, sigma in POWER_PROXY_SD.items()
            }
            for delta in (2, 3, 4, 5, 6)
        },
        "pilot": "unmet: no seed-11 dev pilot exists; delta, sigma and n_required are not filled",
    }


def admit_seed_manifest(
    manifest: dict[str, Any], seed: int, task_ids: list[str], digest: str
) -> bool:
    from proctor_judge.completions import MODEL_REVISION

    return bool(
        manifest.get("backend") == "qlora-grpo"
        and manifest.get("population") == "2.0"
        and manifest.get("model") == JUDGE_MODEL
        and type(manifest.get("model_seed")) is int
        and manifest.get("model_seed") == seed
        and manifest.get("model_revision") == MODEL_REVISION
        and manifest.get("chat_template_contract") == "qwen2.5-instruct-chat-v1"
        and manifest.get("completions_sha256") == digest
        and manifest.get("task_ids") == task_ids
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spread_rule(seed_benefits: list[float], pooled_benefit: float) -> dict[str, Any]:
    spread = statistics.stdev(seed_benefits) if len(seed_benefits) > 1 else 0.0
    return {"spread": round(spread, 6), "holds": pooled_benefit > spread}


def _summary(values: list[float]) -> dict[str, Any]:
    return {"mean": round(sum(values) / len(values), 9), "n": len(values)}


def _floor_blocks() -> dict[str, Any]:
    train_rows = generate_p20("train")
    dev_rows = generate_p20("dev")
    out = {}
    for name, arm in floors(dev_rows, train_rows).items():
        out[name] = {
            profile: _summary(losses_by_cluster(dev_rows, arm, profile)[0])
            for profile in ("audit", "enforce")
        }
    return out


def _input_status(path: Path, absent: str) -> dict[str, Any]:
    if not path.is_file():
        return {"status": absent}
    return {"sha256": sha256_file(path), "status": "present"}


def _external_checker_status() -> dict[str, Any]:
    folder = ROOT / "evidence" / "protocol20" / "external_checker"
    manifests = sorted(folder.glob("**/*.manifest.json")) if folder.is_dir() else []
    if not manifests:
        return {"status": "unmet: pinned external assets were not downloaded or run in wave 1"}
    digest = hashlib.sha256()
    for path in manifests:
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return {"manifests": len(manifests), "sha256": digest.hexdigest(), "status": "present"}


def dev_card() -> dict[str, Any]:
    keys = keys_by_split()
    grammar = {split: len(keys[split]) for split in ("train", "dev", "eval")}
    return {
        "protocol": "2.0-dev-prefreeze",
        "grammar": {"keys_by_split": grammar, "rows_per_key": {"train": 4, "dev": 2, "eval": 4}},
        "power": proxy_power_table(),
        "pilot": {
            "status": "unmet: GPU/model-weight pilot has not run",
            "seed": 11,
            "split": "dev",
        },
        "external_checkers": _external_checker_status(),
        "money_profile": _input_status(
            ROOT / "evidence" / "cost_inputs.json",
            "unmet: cost input hash is integration input",
        ),
        "floors": _floor_blocks(),
        "eval": {"status": "refused before freeze", "freeze_commit": None},
        "post_hoc": False,
    }


def build() -> dict[str, Any]:
    if generate_p20 is None:  # pragma: no cover - the import itself is the wave-1 seam
        raise SystemExit("protocol20 generator unavailable")
    raise SystemExit(
        "protocol 2.0 final card is unmet: freeze commit, eval rows, four admitted seeds, "
        "external predictions and audit labels are absent"
    )


def check() -> None:
    bad = []
    for path, builder in ((DEV_CARD, dev_card),):
        if path.is_file() and path.read_bytes() != card_bytes(builder()):
            bad.append(path.name)
    if CARD.is_file():
        bad.append(f"{CARD.name} exists before the freeze in this wave-1 branch")
    if bad:
        raise SystemExit(f"{bad} do not regenerate byte for byte or violate the freeze boundary")
    print("protocol 2.0 check: no committed card drift; eval remains refused before freeze")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.protocol20")
    parser.add_argument("command", choices=("dev-card", "card", "check"))
    args = parser.parse_args(argv)
    if args.command == "dev-card":
        write(DEV_CARD, dev_card())
    elif args.command == "card":
        write(CARD, build())
    else:
        check()


if __name__ == "__main__":
    main()
