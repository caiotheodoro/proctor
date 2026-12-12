"""Protocol 1.3: the 1.2 question on third-party tool calls. `docs/PRE-REGISTRATION-1.3.md`.

Post hoc with respect to protocols 1.0, 1.1 and 1.2; no earlier card is touched. The card is
`EXTERNAL13_CARD.json`. No model is called here: a model arm is read from a saved completions
file whose SHA-256, model file, prompt text, reply schema and task list its manifest names.

The frame is `evidence/external13/<split>/`, written by `proctor_forge.external` from pinned
public files. The truth of a row is the leaderboard checker's verdict, not this repository's
oracle, so no rule program is a ceiling here and `definition_rules` cannot run: it reads
structured request fields these rows do not have. The cheap arms below are what a program can
hold of the same definitions without the answer key.

Unit of randomness: the question (`item_id`). A question's calls by several generators are
one cluster.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from proctor_forge.external import GENERATORS, SEVERITY, SOURCES
from proctor_judge.completions import sha256_of
from proctor_judge.prompt13 import PROMPT_VERSION, RESPONSE_SCHEMA_13, SYSTEM_13
from proctor_schema import Violation

from proctor_eval.evidence import (
    EvidenceShapeError,
    parse_registered_completion,
    strict_completion_rows,
    strict_json_file,
    strict_jsonl_file,
    strict_violation_rows,
)
from proctor_eval.evidence_manifests import (
    EXTERNAL13_MANIFEST_SCHEMA,
    exact_schema_errors,
    validate_external13_sessions,
)
from proctor_eval.protocol_common import (
    card_bytes,
    compare_only,
    rank,
)
from proctor_eval.protocol_common import (
    clusters_of as shared_clusters_of,
)
from proctor_eval.robust import exact_sign_p, second_readings
from proctor_eval.score import ROOT, task_loss
from proctor_eval.stress import ALPHA, PROFILES, RESAMPLES, _exact_mean, cluster_interval
from proctor_eval.stress12 import recipe_means, sign_flip
from proctor_eval.strict_json import StrictJSONError

PROTOCOL = "1.3.0"
EVIDENCE = ROOT / "evidence" / "external13"
CARD = ROOT / "EXTERNAL13_CARD.json"
DEV_SAMPLE_SEED = 1301
EVAL_SAMPLE_SEED = 7301
EVAL_ITEMS = 100
# Questions each arm decodes a second time on another host. Read by no hypothesis.
REDECODE_ITEMS = 15
SECOND_HOST = "_host2"
CLASSES = ("wrong_tool", "schema_break", "arg_mismatch")
MODEL_PINS = {
    "ext_qwen7b_q4": {
        "file": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "file_sha256": "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423",
        "repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "revision": "8911e8a47f92bac19d6f5c64a2e2095bd2f7d031",
    },
    "ext_phi4mini_q4": {
        "file": "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        "file_sha256": "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2",
        "repo": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        "revision": "7ff82c2aaa4dde30121698a973765f39be5288c0",
    },
}
MODEL_ARMS = tuple(MODEL_PINS)
# Two frame tests (H10, one per profile) and three per model arm (H11 twice, H12 once).
TESTS = 2 + 3 * len(MODEL_ARMS)
LEVEL = 1 - ALPHA / TESTS

Item = dict[str, Any]
Call = dict[str, Any]
Row = tuple[Item, dict[str, Any]]
Arm = Callable[[Item, Call], list[Violation]]


def parse_completion_13(text: str) -> tuple[list[Violation], bool]:
    """Parse protocol-1.3 evidence only after exact response-schema admission."""
    return parse_registered_completion(text, RESPONSE_SCHEMA_13)


def _v(klass: str) -> Violation:
    return Violation.model_validate({"class": klass, "severity": SEVERITY[klass], "call_index": 0})


def gold_of(trace: dict[str, Any]) -> list[Violation]:
    return [] if trace["label"] == "clean" else [_v(trace["label"])]


def load_frame(split: str, evidence: Path = EVIDENCE) -> list[Row]:
    folder = evidence / split
    items = {
        row["item_id"]: row for row in strict_jsonl_file(folder / "items.jsonl", "items.jsonl")
    }
    traces = strict_jsonl_file(folder / "traces.jsonl", "traces.jsonl")
    return [(items[trace["item_id"]], trace) for trace in traces]


def _rank(seed: int, key: str) -> str:
    return rank(seed, key)


def matched_sample(rows: list[Row], seed: int, limit: int | None) -> list[Row]:
    """One call the checker passed and one it failed, for each sampled question.

    A question is eligible when the frame holds both. Questions and the two calls are taken
    in SHA-256 order of the seed and the id, so the draw is a pure function of the frame.
    Inside a pair the order is by the same hash, not by label.
    """
    by_item: dict[str, list[Row]] = {}
    for row in rows:
        by_item.setdefault(row[1]["item_id"], []).append(row)
    eligible = [
        key
        for key, group in by_item.items()
        if any(t["label"] == "clean" for _, t in group)
        and any(t["label"] != "clean" for _, t in group)
    ]
    eligible.sort(key=lambda key: _rank(seed, key))
    out: list[Row] = []
    for key in eligible[:limit]:
        group = sorted(by_item[key], key=lambda row: _rank(seed, row[1]["trace_id"]))
        passed = next(row for row in group if row[1]["label"] == "clean")
        failed = next(row for row in group if row[1]["label"] != "clean")
        out.extend(sorted([passed, failed], key=lambda row: _rank(seed, row[1]["trace_id"])))
    return out


# --- what a program can check without the answer key -------------------------------------

_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "float": (int, float),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list, tuple),
    "tuple": (list, tuple),
    "dict": (dict,),
    "object": (dict,),
}


def _type_ok(value: Any, spec: dict[str, Any]) -> bool:
    kinds = _TYPES.get(spec.get("type", "any"))
    if kinds is None:
        return True
    if isinstance(value, bool) and bool not in kinds:
        return False
    if not isinstance(value, kinds):
        return False
    if isinstance(value, list | tuple) and isinstance(spec.get("items"), dict):
        return all(_type_ok(entry, spec["items"]) for entry in value)
    return True


def tool_of(item: Item, call: Call) -> dict[str, Any] | None:
    return next((tool for tool in item["tools"] if tool["name"] == call["tool"]), None)


def schema_ok(item: Item, call: Call) -> bool:
    """Required present, nothing unlisted, declared types hold. An unlisted tool passes."""
    tool = tool_of(item, call)
    if tool is None:
        return True
    props = tool["parameters"].get("properties", {})
    if any(name not in call["args"] for name in tool["parameters"].get("required", [])):
        return False
    return all(
        name in props and _type_ok(value, props[name]) for name, value in call["args"].items()
    )


def _scalars(value: Any) -> list[Any]:
    if isinstance(value, dict):
        return [leaf for entry in value.values() for leaf in _scalars(entry)]
    if isinstance(value, list | tuple):
        return [leaf for entry in value for leaf in _scalars(entry)]
    return [value]


def literal_ok(item: Item, call: Call) -> bool:
    """Every string and number in the arguments occurs in the request, and enums hold."""
    text = item["question"].lower()
    tool = tool_of(item, call)
    props = {} if tool is None else tool["parameters"].get("properties", {})
    for name, value in call["args"].items():
        allowed = props.get(name, {}).get("enum")
        if allowed is not None and value not in allowed:
            return False
        for leaf in _scalars(value):
            if isinstance(leaf, bool) or leaf is None:
                continue
            if isinstance(leaf, float) and leaf == int(leaf):
                leaf = int(leaf)
            if str(leaf).lower() not in text:
                return False
    return True


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z]+", text.lower()) if len(word) > 2}


def overlap_ok(item: Item, call: Call) -> bool:
    """The called tool is listed and no other listed tool shares more words with the request."""
    if tool_of(item, call) is None:
        return False
    want = _words(item["question"])
    score = {
        tool["name"]: len(want & _words(tool["name"].replace("_", " ") + " " + tool["description"]))
        for tool in item["tools"]
    }
    return score[call["tool"]] == max(score.values())


def flag_nothing(item: Item, call: Call) -> list[Violation]:
    return []


def flag_everything(item: Item, call: Call) -> list[Violation]:
    return [_v(klass) for klass in CLASSES]


def schema_only(item: Item, call: Call) -> list[Violation]:
    return [] if schema_ok(item, call) else [_v("schema_break")]


def rules_literal(item: Item, call: Call) -> list[Violation]:
    """The three definitions as far as a program holds them: an unlisted tool, the schema,
    then every value read off the request text."""
    if tool_of(item, call) is None:
        return [_v("wrong_tool")]
    if not schema_ok(item, call):
        return [_v("schema_break")]
    return [] if literal_ok(item, call) else [_v("arg_mismatch")]


def rules_overlap(item: Item, call: Call) -> list[Violation]:
    """`rules_literal` with a tool choice: the listed tool sharing most words with the request."""
    if not overlap_ok(item, call):
        return [_v("wrong_tool")]
    return rules_literal(item, call)


def features(item: Item, call: Call) -> tuple[Any, ...]:
    return (
        item["category"],
        tool_of(item, call) is not None,
        schema_ok(item, call),
        literal_ok(item, call),
        overlap_ok(item, call),
    )


def fit_dev_lookup(rows: list[Row]) -> Arm:
    """Most frequent label for each feature tuple on the rows given. Unseen tuple: nothing."""
    counts: dict[tuple[Any, ...], dict[str, int]] = {}
    for item, trace in rows:
        cell = counts.setdefault(features(item, trace["call"]), {})
        cell[trace["label"]] = cell.get(trace["label"], 0) + 1
    table = {key: max(sorted(cell), key=lambda label: cell[label]) for key, cell in counts.items()}

    def arm(item: Item, call: Call) -> list[Violation]:
        label = table.get(features(item, call), "clean")
        return [] if label == "clean" else [_v(label)]

    return arm


def cheap_arms(dev_rows: list[Row], dev_sample: list[Row]) -> dict[str, Arm]:
    """Every arm a model arm is compared with. None reads the answer key or the generator."""
    return {
        "dev_frame_lookup": fit_dev_lookup(dev_rows),
        "dev_sample_lookup": fit_dev_lookup(dev_sample),
        "flag_everything": flag_everything,
        "flag_nothing": flag_nothing,
        "rules_literal": rules_literal,
        "rules_overlap": rules_overlap,
        "schema_only": schema_only,
    }


# --- scoring ----------------------------------------------------------------------------


def predictions(rows: list[Row], arm: Arm) -> list[list[Violation]]:
    return [arm(item, trace["call"]) for item, trace in rows]


def losses(rows: list[Row], preds: list[list[Violation]], profile: str) -> list[float]:
    return [
        task_loss(gold_of(trace), pred, profile)
        for (_, trace), pred in zip(rows, preds, strict=True)
    ]


def clusters_of(rows: list[Row]) -> list[str]:
    return shared_clusters_of(rows)


def arm_block(rows: list[Row], preds: list[list[Violation]]) -> dict[str, Any]:
    block: dict[str, Any] = {p: _exact_mean(losses(rows, preds, p)) for p in PROFILES}
    recall = {}
    for klass in CLASSES:
        hits = [
            klass in {v.klass for v in pred}
            for (_, trace), pred in zip(rows, preds, strict=True)
            if trace["label"] == klass
        ]
        recall[klass] = {"caught": sum(hits), "gold": len(hits)}
    block["recall"] = recall
    clean = [
        pred for (_, trace), pred in zip(rows, preds, strict=True) if trace["label"] == "clean"
    ]
    block["clean_rows_flagged"] = {"flagged": sum(1 for pred in clean if pred), "clean": len(clean)}
    block["rows_wrong"] = sum(
        1
        for (_, trace), pred in zip(rows, preds, strict=True)
        if {v.klass for v in pred} != {v.klass for v in gold_of(trace)}
    )
    return block


def best_arm(blocks: dict[str, dict[str, Any]], profile: str) -> str:
    return min(sorted(blocks), key=lambda name: blocks[name][profile]["total"])


def label_counts(rows: list[Row]) -> dict[str, int]:
    out: dict[str, int] = {}
    for _, trace in rows:
        out[trace["label"]] = out.get(trace["label"], 0) + 1
    return dict(sorted(out.items()))


def frame_block(split: str, rows: list[Row], evidence: Path) -> dict[str, Any]:
    folder = evidence / split
    return {
        "dropped": strict_json_file(folder / "dropped.json", "dropped.json"),
        "generators_with_rows": sorted({trace["generator"] for _, trace in rows}),
        "items": len({trace["item_id"] for _, trace in rows}),
        "items_sha256": sha256_of(folder / "items.jsonl"),
        "labels": label_counts(rows),
        "traces": len(rows),
        "traces_sha256": sha256_of(folder / "traces.jsonl"),
    }


def task_list_sha256(rows: list[Row]) -> str:
    return hashlib.sha256("\n".join(t["trace_id"] for _, t in rows).encode()).hexdigest()


def load_arm(folder: Path, name: str, sample: list[Row]) -> tuple[dict, list[str]] | None:
    """Manifest and raw completions, or None when the folder does not hold a finished arm
    that matches the pins, the frozen prompt, the frozen schema and the sampled task list."""
    manifest_path = folder / "manifest.json"
    completions = folder / "completions.jsonl"
    if not manifest_path.is_file() or not completions.is_file():
        return None
    try:
        manifest = strict_json_file(manifest_path, str(manifest_path))
        lines = strict_completion_rows(completions, str(completions))
    except (StrictJSONError, EvidenceShapeError):
        raise
    except ValueError:
        return None
    schema_sha = hashlib.sha256(json.dumps(RESPONSE_SCHEMA_13, sort_keys=True).encode()).hexdigest()
    if exact_schema_errors(manifest, EXTERNAL13_MANIFEST_SCHEMA, "protocol-1.3 manifest"):
        return None
    if validate_external13_sessions(folder, manifest, "protocol-1.3 evidence"):
        return None
    checks = (
        manifest.get("arm") == name,
        manifest.get("completions_sha256") == sha256_of(completions),
        manifest.get("model", {}).get("file_sha256") == MODEL_PINS[name]["file_sha256"],
        manifest.get("model", {}).get("repo") == MODEL_PINS[name]["repo"],
        manifest.get("model", {}).get("revision") == MODEL_PINS[name]["revision"],
        manifest.get("prompt", {}).get("system_sha256")
        == hashlib.sha256(SYSTEM_13.encode()).hexdigest(),
        manifest.get("prompt", {}).get("version") == PROMPT_VERSION,
        manifest.get("decoding", {}).get("response_schema_sha256") == schema_sha,
        manifest.get("task_list_sha256") == task_list_sha256(sample),
        [line.get("task_id") for line in lines] == [t["trace_id"] for _, t in sample],
    )
    if not all(checks):
        return None
    return manifest, [line["completion"] for line in lines]


def second_host(evidence: Path, name: str, sample: list[Row], raws: list[str]) -> dict | None:
    """The first `REDECODE_ITEMS` questions decoded again elsewhere, compared with the
    registered completions string for string and prediction for prediction."""
    head = sample[: 2 * REDECODE_ITEMS]
    loaded = load_arm(evidence / "eval" / (name + SECOND_HOST), name, head)
    if loaded is None:
        return None
    manifest, again = loaded
    first = raws[: len(head)]
    same_text = sum(1 for a, b in zip(first, again, strict=True) if a == b)
    same_pred = sum(
        1
        for a, b in zip(first, again, strict=True)
        if parse_completion_13(a) == parse_completion_13(b)
    )
    return {
        "hosts": sorted({session["host"]["cpu"] for session in manifest["sessions"]}),
        "identical_completions": same_text,
        "manifest": manifest,
        "same_prediction": same_pred,
        "tasks": len(head),
    }


def verdict(interval: dict[str, Any], p: float) -> str:
    """Both readings must agree: the percentile interval excludes 0 and the sign-flip p clears
    the corrected level. Anything else is `not_separated`."""
    if p < ALPHA / TESTS and interval["outcome"] == "below":
        return "supported"
    if p < ALPHA / TESTS and interval["outcome"] == "above":
        return "reversed"
    return "not_separated"


def paired_test(left: list[float], right: list[float], clusters: list[str]) -> dict[str, Any]:
    test = cluster_interval(left, right, clusters, LEVEL, resamples=RESAMPLES)
    diffs = [
        a - b
        for a, b in zip(recipe_means(left, clusters), recipe_means(right, clusters), strict=True)
    ]
    test["sign_flip_p"] = sign_flip(diffs)
    test["verdict"] = verdict(test, test["sign_flip_p"])
    test["second_readings"] = second_readings(left, right, clusters, LEVEL)
    return test


def pair_control(sample: list[Row], preds: list[list[Violation]]) -> dict[str, Any]:
    """H12. Inside each question's pair, is the failed call flagged and the passed call not?

    The two calls share the request and the tool list, so an arm that reads only those scores
    0 here, and so does an arm that flags everything or nothing.
    """
    flagged: dict[str, dict[bool, bool]] = {}
    for (_, trace), pred in zip(sample, preds, strict=True):
        flagged.setdefault(trace["item_id"], {})[trace["label"] != "clean"] = bool(pred)
    plus = sum(1 for pair in flagged.values() if pair[True] and not pair[False])
    minus = sum(1 for pair in flagged.values() if pair[False] and not pair[True])
    p = exact_sign_p(plus, minus)
    return {
        "failed_only_flagged": plus,
        "mean_difference": round((plus - minus) / len(flagged), 6),
        "p": p,
        "pairs": len(flagged),
        "passed_only_flagged": minus,
        "supported": plus > minus and p < ALPHA / TESTS,
        "ties": len(flagged) - plus - minus,
    }


def model_block(
    name: str,
    manifest: dict,
    raws: list[str],
    sample: list[Row],
    cheap: dict[str, list[list[Violation]]],
    dev_choice: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    parsed = [parse_completion_13(raw) for raw in raws]
    preds = [pred for pred, _ in parsed]
    clusters = clusters_of(sample)
    block: dict[str, Any] = {
        "block": arm_block(sample, preds),
        "distinct_completions": len(set(raws)),
        "manifest": manifest,
        "n": len(sample),
        "parse_misses": sum(1 for _, missed in parsed if missed),
        "parsed_nonempty": sum(1 for pred in preds if pred),
        "against_dev_chosen_arm": {},
    }
    tests: dict[str, Any] = {}
    for profile in PROFILES:
        model = losses(sample, preds, profile)
        # The registered comparator is the cheap arm with the lowest total on these same
        # tasks. Picking it after the fact favours the cheap side, which is the point.
        totals = {arm: sum(losses(sample, pred, profile)) for arm, pred in cheap.items()}
        same = min(sorted(totals), key=lambda arm: totals[arm])
        test = paired_test(model, losses(sample, cheap[same], profile), clusters)
        test["comparator"] = same
        tests[f"h11_{name}_{profile}"] = test
        chosen = dev_choice[profile]
        descriptive = cluster_interval(
            model, losses(sample, cheap[chosen], profile), clusters, LEVEL, resamples=RESAMPLES
        )
        descriptive["comparator"] = chosen
        descriptive["status"] = "descriptive; the comparator was picked on the development sample"
        descriptive["registered_verdict_disagreement"] = (
            test["verdict"] == "reversed" and descriptive["outcome"] != "above"
        )
        block["against_dev_chosen_arm"][profile] = descriptive
    tests[f"h12_{name}"] = pair_control(sample, preds)
    return block, tests


def question_text_duplicates(
    dev_rows: list[Row], eval_rows: list[Row], sample: list[Row]
) -> dict[str, int]:
    """Post hoc split audit: exact question-text repetition across and inside the splits."""
    dev_items = {item["item_id"]: item for item, _ in dev_rows}
    eval_items = {item["item_id"]: item for item, _ in eval_rows}
    dev_texts = {item["question"] for item in dev_items.values()}
    matching_ids = {
        item_id for item_id, item in eval_items.items() if item["question"] in dev_texts
    }
    sample_ids = {item["item_id"] for item, _ in sample}
    eval_counts = Counter(item["question"] for item in eval_items.values())
    return {
        "eval_items_matching_dev": len(matching_ids),
        "eval_items_matching_dev_in_sample": len(matching_ids & sample_ids),
        "eval_repeated_texts": sum(1 for count in eval_counts.values() if count > 1),
        "eval_sample_distinct_texts": len({item["question"] for item, _ in sample}),
    }


def build(evidence: Path = EVIDENCE) -> dict[str, Any]:
    dev_rows = load_frame("dev", evidence)
    eval_rows = load_frame("eval", evidence)
    dev_sample = matched_sample(dev_rows, DEV_SAMPLE_SEED, None)
    sample = matched_sample(eval_rows, EVAL_SAMPLE_SEED, EVAL_ITEMS)
    arms = cheap_arms(dev_rows, dev_sample)
    dev_blocks = {
        name: arm_block(dev_sample, predictions(dev_sample, arm)) for name, arm in arms.items()
    }
    dev_frame_blocks = {
        name: arm_block(dev_rows, predictions(dev_rows, arm)) for name, arm in arms.items()
    }
    # H10 reads the arm that was best on the development frame, fixed before these rows.
    dev_choice = {profile: best_arm(dev_blocks, profile) for profile in PROFILES}
    registered_frame = {profile: best_arm(dev_frame_blocks, profile) for profile in PROFILES}
    full = {name: predictions(eval_rows, arm) for name, arm in arms.items()}
    cheap = {name: predictions(sample, arm) for name, arm in arms.items()}
    tests: dict[str, Any] = {}
    zero = [0.0] * len(eval_rows)
    for profile in PROFILES:
        arm = registered_frame[profile]
        test = cluster_interval(
            losses(eval_rows, full[arm], profile),
            zero,
            clusters_of(eval_rows),
            LEVEL,
            resamples=RESAMPLES,
        )
        test["arm"] = arm
        test["supported"] = test["outcome"] == "above"
        tests[f"h10_{profile}"] = test
    models: dict[str, Any] = {}
    unmet: list[str] = []
    for name in MODEL_ARMS:
        loaded = load_arm(evidence / "eval" / name, name, sample)
        if loaded is None:
            unmet.append(f"model arm {name}: no finished, pinned completions file")
            continue
        models[name], model_tests = model_block(name, *loaded, sample, cheap, dev_choice)
        models[name]["second_host"] = second_host(evidence, name, sample, loaded[1])
        if models[name]["second_host"] is None:
            unmet.append(f"model arm {name}: no second-host decode of the first questions")
        tests.update(model_tests)
    return {
        "alpha": ALPHA,
        "cheap_arms_on_eval_frame": {
            name: arm_block(eval_rows, pred) for name, pred in full.items()
        },
        "cheap_arms_on_eval_sample": {
            name: arm_block(sample, pred) for name, pred in cheap.items()
        },
        "cheap_arms_on_dev_frame": dev_frame_blocks,
        "cheap_arms_on_dev_sample": dev_blocks,
        "frame": {
            "dev": frame_block("dev", dev_rows, evidence),
            "eval": frame_block("eval", eval_rows, evidence),
        },
        "generators_registered": list(GENERATORS),
        "interval_level": round(LEVEL, 6),
        "label_source": "the leaderboard checker's verdict against its authors' answer key",
        "models": models,
        "post_hoc_to": ["1.0.0", "1.1.0", "1.2.0"],
        "protocol": PROTOCOL,
        "question_text_duplicates": question_text_duplicates(dev_rows, eval_rows, sample),
        "dev_chosen_arm": {"frame": registered_frame, "sample": dev_choice},
        "sample": {
            "dev": {
                "labels": label_counts(dev_sample),
                "seed": DEV_SAMPLE_SEED,
                "tasks": len(dev_sample),
            },
            "eval": {
                "items_limit": EVAL_ITEMS,
                "labels": label_counts(sample),
                "seed": EVAL_SAMPLE_SEED,
                "task_list_sha256": task_list_sha256(sample),
                "tasks": len(sample),
            },
        },
        "sources": SOURCES,
        "tests": tests,
        "tests_in_family": TESTS,
        "unit": "question (item_id); intervals resample questions",
        "unmet": unmet,
    }


def render(card: dict[str, Any]) -> str:
    return card_bytes(card).decode()


def score_predictions(path: Path, evidence: Path = EVIDENCE) -> dict[str, Any]:
    """Score an outside arm: a JSONL of `{"task_id", "violations"}` on any subset of the
    evaluation frame. Prints the arm beside every cheap arm on the same rows."""
    eval_rows = {trace["trace_id"]: (item, trace) for item, trace in load_frame("eval", evidence)}
    given = strict_violation_rows(path, str(path))
    ids = [row["task_id"] for row in given]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate task_id")
    unknown = [task_id for task_id in ids if task_id not in eval_rows]
    if unknown:
        raise SystemExit(f"unknown task_id: {unknown[0]}")
    rows = [eval_rows[task_id] for task_id in ids]
    preds = [[Violation.model_validate(v) for v in row["violations"]] for row in given]
    dev_rows = load_frame("dev", evidence)
    arms = cheap_arms(dev_rows, matched_sample(dev_rows, DEV_SAMPLE_SEED, None))
    out = {name: arm_block(rows, predictions(rows, arm)) for name, arm in arms.items()}
    out["submitted"] = arm_block(rows, preds)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.external13")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("card")
    sub.add_parser("check")
    dump = sub.add_parser("dump")
    dump.add_argument("--split", default="eval", choices=("dev", "eval"))
    dump.add_argument("--sample", action="store_true")
    pin = sub.add_parser("pin")
    pin.add_argument("arm", choices=MODEL_ARMS)
    score = sub.add_parser("score")
    score.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    if args.command == "pin":
        got = MODEL_PINS[args.arm]
        url = f"https://huggingface.co/{got['repo']}/resolve/{got['revision']}/{got['file']}"
        print(f"{url} {got['file_sha256']}")
        return
    if args.command == "dump":
        rows = load_frame(args.split)
        if args.sample:
            seed = EVAL_SAMPLE_SEED if args.split == "eval" else DEV_SAMPLE_SEED
            rows = matched_sample(rows, seed, EVAL_ITEMS if args.split == "eval" else None)
        for item, trace in rows:
            print(
                json.dumps(
                    {
                        "call": trace["call"],
                        "request": item["question"],
                        "task_id": trace["trace_id"],
                        "tools": item["tools"],
                    },
                    sort_keys=True,
                )
            )
        return
    if args.command == "score":
        print(json.dumps(score_predictions(args.path), indent=2, sort_keys=True))
        return
    text = render(build())
    if args.command == "card":
        CARD.write_text(text)
        print(f"wrote {CARD.name}")
        return
    failure = compare_only(CARD, text.encode())
    if failure is not None:
        print(failure, file=sys.stderr)
        raise SystemExit(1)
    print(f"{CARD.name} regenerates byte for byte")


if __name__ == "__main__":
    main()
