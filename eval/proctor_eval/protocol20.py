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

import proctor_forge.protocol20 as forge_protocol20
from proctor_forge.protocol20 import (
    P20_BOOTSTRAP_SEED,
    generate_p20,
    keys_by_split,
    valid_freeze_commit,
)
from proctor_forge.shape import shape_key
from proctor_schema import JUDGE_MODEL, MODEL_SEEDS, Task, Trace, Violation
from proctor_schema_check import schema_only

import proctor_eval.protocol20_power as _p20_power
from proctor_eval.posthoc import fit_train_lookup, flag_nothing, train_lookup_arm
from proctor_eval.protocol20_exact import (
    _exact_bool,
    _exact_int,
    _exact_str,
    _finite_number,
    _hex_digest,
    _number_vector,
    _string_vector,
    _validate_statistical_inputs,
)
from proctor_eval.protocol20_power import pilot_power_table, proxy_power_table
from proctor_eval.protocol_common import card_bytes, compare_only, rank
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
POWER_Z = _p20_power.POWER_Z

# Public re-exports keep the registered `proctor_eval.protocol20` API while the
# implementation stays below the repository module-size budget.
mdd_at_clusters = _p20_power.mdd_at_clusters
pilot_power_inputs = _p20_power.pilot_power_inputs
power_required = _p20_power.power_required
round_up_multiple = _p20_power.round_up_multiple
sigma_upper_inflation = _p20_power.sigma_upper_inflation
stress12_proxy_sigmas = _p20_power.stress12_proxy_sigmas
wilson_hilferty_chi2_lower = _p20_power.wilson_hilferty_chi2_lower


def write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(card_bytes(payload).decode())


def min_benefit(
    floors: dict[str, list[float]],
    model: list[float],
    clusters: list[str],
    resamples: int = 10_000,
    seed: int = P20_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    floors, model, clusters, resamples, seed = _validate_statistical_inputs(
        floors, model, clusters, resamples, seed
    )
    rows: dict[str, list[int]] = {}
    for index, cluster in enumerate(clusters):
        rows.setdefault(cluster, []).append(index)
    keys = sorted(rows)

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
    binding = min(f, key=lambda n: (sum(f[n]) / len(keys), n))
    return {
        "benefit": round(point, 6),
        "binding_floor": binding,
        "clusters": len(keys),
        "lo": round(_quantile(draws, 0.025), 6),
        "hi": round(_quantile(draws, 0.975), 6),
        "p_one_sided": round((1 + sum(d <= 0 for d in draws)) / (1 + resamples), 6),
    }


def holm(ps: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Holm step-down rejection flags for an exact nonempty finite family."""
    if type(ps) is not dict or not ps:
        raise ValueError("Holm needs a nonempty exact dict of p-values")
    if not all(_exact_str(name) and name for name in ps):
        raise ValueError("Holm hypothesis names are nonempty exact strings")
    if not all(_finite_number(value) and 0.0 <= float(value) <= 1.0 for value in ps.values()):
        raise ValueError("Holm p-values are finite numbers in [0, 1]")
    if not _finite_number(alpha) or not 0.0 < float(alpha) < 1.0:
        raise ValueError("Holm alpha is a finite number in (0, 1)")
    typed = {name: float(value) for name, value in ps.items()}
    out, stopped = {}, False
    for position, name in enumerate(sorted(typed, key=lambda n: (typed[n], n))):
        stopped = stopped or typed[name] > float(alpha) / (len(typed) - position)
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
    """Predict the majority label of the nearest train `shape_key` by token Jaccard.

    Exact keys win first. Otherwise the maximum Jaccard similarity is used; ties are
    deterministic because candidate keys are sorted before scanning. This floor reads
    train gold labels and no eval gold label.
    """
    table = fit_train_nearest(train_rows)
    if not table:
        raise ValueError("train_nearest needs at least one train row")
    tokenized = {key: _tokens(key) for key in sorted(table)}

    def predict(task: Task, trace: Trace) -> list[Violation]:
        key = shape_key(task, trace)
        if key in table:
            return _violations_from_label(table[key])
        mine = _tokens(key)
        best_score = -1.0
        best = ""
        for other in sorted(tokenized):
            score = len(mine & tokenized[other]) / len(mine | tokenized[other])
            if score > best_score:
                best_score = score
                best = other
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
        clusters.append(shape_key(task, trace))
    return losses, clusters


def eval_order(keys: list[str]) -> list[str]:
    """The registered eval-key order once `n_required` is known."""
    return sorted(
        _string_vector("eval keys", keys),
        key=lambda key: rank("proctor-2.0", f"eval-order|{key}"),
    )


def select_eval_keys(n_required: int) -> dict[str, Any]:
    """The registered first-`n` eval-key selection; key metadata only, never eval rows."""
    if not _exact_int(n_required) or n_required <= 0:
        raise ValueError("required eval clusters are a positive exact integer")
    ordered = eval_order(sorted(keys_by_split()["eval"]))
    selected = ordered[: min(n_required, len(ordered))]
    return {
        "available_eval_keys": len(ordered),
        "n_required": n_required,
        "selected_key_count": len(selected),
        "selected_keys": selected,
        "underpowered_at_delta": n_required > len(ordered),
    }


def _ids_with_prefix(rows: list[tuple[Task, Trace]], prefix: str) -> list[str] | None:
    if type(rows) is not list or not rows:
        return None
    ids = [task.task_id for task, _trace in rows]
    if not all(_exact_str(item) and item.startswith(prefix) for item in ids):
        return None
    return ids


def _eval_ids(rows: list[tuple[Task, Trace]]) -> list[str] | None:
    return _ids_with_prefix(rows, "p20-eval-")


def admitted_seed(rows: list[tuple[Task, Trace]], folder: Path, seed: int) -> dict[str, Any] | None:
    """One eval seed's manifest plus recomputed completions, or None when either fails closed."""
    from proctor_judge.completions import rescore

    if not isinstance(folder, Path) or not _exact_int(seed):
        return None
    task_ids = _eval_ids(rows)
    if task_ids is None:
        return None
    manifest_path = folder / "manifest.json"
    completions = folder / "eval.completions.jsonl"
    if not manifest_path.is_file() or not completions.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
        digest = sha256_file(completions)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not admit_seed_manifest(manifest, seed, task_ids, digest):
        return None
    scored = rescore(completions, rows, digest)
    if scored is None or not _manifest_eval_matches(manifest, scored):
        return None
    return {"manifest": manifest, "scored": scored}


def admitted_trained_seeds(
    rows: list[tuple[Task, Trace]], evidence_root: Path | None = None
) -> dict[int, dict[str, Any]] | None:
    """All four admitted trained seeds in registered seed order, or None if any is unfit."""
    root = ROOT / "evidence" / "protocol20" / "train" if evidence_root is None else evidence_root
    admitted: dict[int, dict[str, Any]] = {}
    for seed in MODEL_SEEDS:
        item = admitted_seed(rows, root / f"seed-{seed}", seed)
        if item is None:
            return None
        admitted[seed] = item
    return admitted


def admitted_pilot(
    rows: list[tuple[Task, Trace]], folder: Path, seed: int = 11
) -> dict[str, Any] | None:
    """The seed-11 dev pilot's manifest plus recomputed completions, or None when unfit.

    This is dev-only recipe-selection machinery. A pilot admitted here is never an H20 row,
    never substitutes for one of the four eval seeds, and is not synthesized when absent.
    """
    from proctor_judge.completions import rescore

    if not isinstance(folder, Path) or not _exact_int(seed) or seed != 11:
        return None
    task_ids = _ids_with_prefix(rows, "p20-dev-")
    if task_ids is None:
        return None
    manifest_path = folder / "manifest.json"
    completions = folder / "dev.completions.jsonl"
    if not manifest_path.is_file() or not completions.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
        digest = sha256_file(completions)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not admit_seed_manifest(manifest, seed, task_ids, digest):
        return None
    scored = rescore(completions, rows, digest)
    if scored is None or not _manifest_split_matches(manifest, scored, "dev"):
        return None
    return {"manifest": manifest, "scored": scored}


def h20_statuses(
    benefits: dict[str, dict[str, Any]],
    seed_benefits: dict[str, list[float]],
    admitted_seeds: int,
    underpowered: bool = False,
) -> dict[str, dict[str, Any]]:
    """Registered decision shape for H20. Inputs are evidence; this function invents none."""
    profiles = ("audit", "enforce")
    if type(benefits) is not dict or set(benefits) != set(profiles):
        raise ValueError("H20 needs exactly the audit and enforce benefit blocks")
    if type(seed_benefits) is not dict or set(seed_benefits) != set(profiles):
        raise ValueError("H20 needs exactly the audit and enforce per-seed benefits")
    if not _exact_int(admitted_seeds) or not 0 <= admitted_seeds <= len(MODEL_SEEDS):
        raise ValueError("admitted seed count is an exact integer from zero through four")
    if not _exact_bool(underpowered):
        raise ValueError("underpowered is an exact boolean")
    typed: dict[str, dict[str, float]] = {}
    for profile in profiles:
        block = benefits[profile]
        if type(block) is not dict:
            raise ValueError("each H20 benefit block is an exact dict")
        converted = {}
        for name in ("benefit", "lo", "hi", "p_one_sided"):
            if not _finite_number(block.get(name)):
                raise ValueError(f"H20 {profile}.{name} is a finite number")
            converted[name] = float(block[name])
        if not 0.0 <= converted["p_one_sided"] <= 1.0:
            raise ValueError("H20 p-values are in [0, 1]")
        if converted["lo"] > converted["hi"]:
            raise ValueError("H20 interval lower bound exceeds its upper bound")
        typed[profile] = converted
    rejected = holm({profile: typed[profile]["p_one_sided"] for profile in profiles})
    out = {}
    for profile in profiles:
        block = typed[profile]
        partial = _number_vector(f"{profile} seed benefits", seed_benefits[profile], nonempty=False)
        if len(partial) != admitted_seeds:
            raise ValueError("seed benefit count must equal the admitted seed count")
        if admitted_seeds == len(MODEL_SEEDS):
            spread = spread_rule(partial, block["benefit"])
        else:
            spread = {"holds": False, "status": "unmet: four admitted seeds are absent"}
        if admitted_seeds != len(MODEL_SEEDS):
            verdict = "unmet"
        elif block["hi"] < 0.0:
            verdict = "reversed"
        elif block["benefit"] > 0.0 and rejected[profile] and spread["holds"]:
            verdict = "supported"
        else:
            verdict = "not_separated"
        out[profile] = {
            "holm_rejects": rejected[profile],
            "spread": spread,
            "underpowered_at_delta": underpowered if verdict == "not_separated" else False,
            "verdict": verdict,
        }
    return out


def _is_exact_string_list(value: object, *, nonempty: bool = True) -> bool:
    return (
        type(value) is list
        and (not nonempty or bool(value))
        and all(_exact_str(item) and bool(item) for item in value)
    )


def admit_seed_manifest(
    manifest: dict[str, Any], seed: int, task_ids: list[str], digest: str
) -> bool:
    """Type-exact manifest gate. Float, string and boolean lookalikes are not evidence."""
    from proctor_judge.completions import MODEL_REVISION

    if type(manifest) is not dict or not _exact_int(seed):
        return False
    if not _is_exact_string_list(task_ids) or not _hex_digest(digest):
        return False
    return bool(
        manifest.get("backend") == "qlora-grpo"
        and manifest.get("population") == "2.0"
        and manifest.get("model") == JUDGE_MODEL
        and _exact_int(manifest.get("model_seed"))
        and manifest.get("model_seed") == seed
        and manifest.get("model_revision") == MODEL_REVISION
        and manifest.get("chat_template_contract") == "qwen2.5-instruct-chat-v1"
        and _hex_digest(manifest.get("completions_sha256"))
        and manifest.get("completions_sha256") == digest
        and _is_exact_string_list(manifest.get("task_ids"))
        and manifest.get("task_ids") == task_ids
        and manifest.get("splits_excluded") == ["eval"]
        and _is_exact_string_list(manifest.get("splits_excluded"))
        and type(manifest.get("training")) is dict
        and _exact_bool(manifest["training"].get("mask_prompt"))
        and manifest["training"].get("mask_prompt") is True
    )


def _manifest_split_matches(manifest: dict[str, Any], scored: dict[str, Any], split: str) -> bool:
    """The manifest's stated counts and losses exactly equal the rescored bytes."""
    from proctor_judge.completions import mean

    block = manifest.get("eval")
    if type(split) is not str or split not in ("dev", "eval"):
        return False
    if type(block) is not dict or block.get("split") != split:
        return False
    exact_counts = all(
        _exact_int(block.get(name)) and block.get(name) == scored[name]
        for name in ("n", "parse_misses", "parsed_nonempty")
    )
    exact_losses = all(
        _finite_number(block.get(name))
        and type(block.get(name)) is float
        and block.get(name) == mean(scored["losses"][profile])
        for name, profile in (("audit_loss", "audit"), ("enforce_loss", "enforce"))
    )
    return exact_counts and exact_losses


def _manifest_eval_matches(manifest: dict[str, Any], scored: dict[str, Any]) -> bool:
    return _manifest_split_matches(manifest, scored, "eval")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spread_rule(seed_benefits: list[float], pooled_benefit: float) -> dict[str, Any]:
    """The registered four-seed sample-SD spread rule, with exact numeric typing."""
    values = _number_vector("seed benefits", seed_benefits)
    if len(values) != len(MODEL_SEEDS):
        raise ValueError("the spread rule needs exactly four seed benefits")
    if not _finite_number(pooled_benefit):
        raise ValueError("pooled benefit is a finite number")
    spread = statistics.stdev(values)
    return {"spread": round(spread, 6), "holds": float(pooled_benefit) > spread}


def _summary(values: list[float]) -> dict[str, Any]:
    return {"mean": round(sum(values) / len(values), 9), "n": len(values)}


def _floor_loss_vectors(
    dev_rows: list[tuple[Task, Trace]], train_rows: list[tuple[Task, Trace]]
) -> tuple[dict[str, dict[str, list[float]]], list[str]]:
    """Row-level floor losses by profile, plus their shared exact shape-key clusters."""
    vectors: dict[str, dict[str, list[float]]] = {}
    shared_clusters: list[str] = []
    for name, arm in floors(dev_rows, train_rows).items():
        vectors[name] = {}
        for profile in ("audit", "enforce"):
            losses, clusters = losses_by_cluster(dev_rows, arm, profile)
            if shared_clusters and clusters != shared_clusters:
                raise ValueError("floor cluster order drifted")
            shared_clusters = shared_clusters or clusters
            vectors[name][profile] = losses
    return vectors, shared_clusters


def _floor_blocks() -> dict[str, Any]:
    train_rows = generate_p20("train")
    dev_rows = generate_p20("dev")
    vectors, _clusters = _floor_loss_vectors(dev_rows, train_rows)
    return {
        name: {profile: _summary(vectors[name][profile]) for profile in ("audit", "enforce")}
        for name in vectors
    }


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


def _pilot_inputs(eval_keys: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Admitted seed-11 dev power inputs, or an explicit unresolved status when absent."""
    folder = ROOT / "evidence" / "protocol20" / "pilot" / "seed-11"
    base = {"seed": 11, "split": "dev"}
    if not (folder / "manifest.json").is_file() or not (folder / "dev.completions.jsonl").is_file():
        return {
            **base,
            "status": "unmet: no admitted seed-11 dev pilot evidence exists",
        }, None
    dev_rows = generate_p20("dev")
    admitted = admitted_pilot(dev_rows, folder, 11)
    if admitted is None:
        return {
            **base,
            "status": "unmet: seed-11 dev pilot evidence fails hash, order, type or loss admission",
        }, None
    train_rows = generate_p20("train")
    vectors, clusters = _floor_loss_vectors(dev_rows, train_rows)
    floors_by_profile = {
        profile: {name: vectors[name][profile] for name in vectors}
        for profile in ("audit", "enforce")
    }
    table = pilot_power_table(floors_by_profile, admitted["scored"]["losses"], clusters, eval_keys)
    return {
        **base,
        "parse_misses": admitted["scored"]["parse_misses"],
        "parsed_nonempty": admitted["scored"]["parsed_nonempty"],
        "status": "admitted_dev_pilot",
    }, table


def dev_card() -> dict[str, Any]:
    keys = keys_by_split()
    grammar = {split: len(keys[split]) for split in ("train", "dev", "eval")}
    pilot, pilot_power = _pilot_inputs(grammar["eval"])
    power = proxy_power_table()
    power["proxy_sigma"] = power.pop("sigma")
    unresolved_power = "unresolved: no admitted seed-11 dev pilot exists"
    power["delta"] = {"status": unresolved_power}
    power["sigma"] = {"status": unresolved_power}
    power["n_required"] = {"status": unresolved_power}
    power["mdd_at_E"] = {"status": unresolved_power}
    if pilot_power is not None:
        power["pilot_inputs"] = pilot_power
        power["delta"] = pilot_power["delta"]
        power["sigma"] = pilot_power["sigma"]
        power["n_required"] = pilot_power["n_required"]
        power["mdd_at_E"] = pilot_power["mdd_at_E"]
        power["binding_floor"] = pilot_power["binding_floor"]
        power["eval_keys"] = pilot_power["eval_keys"]
    return {
        "protocol": "2.0-dev-prefreeze",
        "grammar": {"keys_by_split": grammar, "rows_per_key": {"train": 4, "dev": 2, "eval": 4}},
        "power": power,
        "pilot": pilot,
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
    freeze = forge_protocol20.P20_FREEZE_COMMIT
    if freeze is None:
        raise SystemExit(
            "protocol 2.0 final card is unmet: no genuine freeze commit exists; eval rows, "
            "four admitted seeds, external predictions and audit labels are absent"
        )
    if not valid_freeze_commit(freeze):
        raise SystemExit("protocol 2.0 freeze commit is not a 40-hex commit id")
    raise SystemExit(
        "protocol 2.0 final card is unmet: eval rows, four admitted seeds, "
        "external predictions and audit labels are absent"
    )


def check() -> None:
    bad = []
    for path, builder in ((DEV_CARD, dev_card),):
        if path.is_file() and compare_only(path, card_bytes(builder())) is not None:
            bad.append(path.name)
    if CARD.is_file() and forge_protocol20.P20_FREEZE_COMMIT is None:
        bad.append(f"{CARD.name} exists before the freeze in this pre-freeze branch")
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
