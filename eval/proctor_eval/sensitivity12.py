"""Post hoc second readings of the four protocol 1.2 H8 tests. `docs/DECISIONS.md` 2026-12-04.

Protocol 1.2 registered one reading of H8: a percentile bootstrap over recipes at one seed.
Its card also printed a sign-flip p and a minimum detectable difference, and the README
quoted neither beside the verdict. This module recomputes each H8 difference from the
committed completions, checks it against `STRESS12_CARD.json`, and writes what four other
readings say into `STRESS12_SENSITIVITY.json`. It edits no frozen file and changes no
registered verdict: the card's `supported` and `outcome` fields stay what they are. What it
adds is `robust`, which is true only when every reading agrees with the registered one.

No model is called.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from proctor_forge.stress import recipe_of

from proctor_eval.evidence import strict_json_file, verify_frozen_bytes
from proctor_eval.robust import second_readings
from proctor_eval.score import ROOT
from proctor_eval.stress import (
    ALPHA,
    PROFILES,
    _losses_for_frozen_bytes,
    generate_stress,
    predictions,
)
from proctor_eval.stress12 import (
    _FROZEN_PROTOCOL12_SHA256,
    CARD,
    MODEL_ARMS,
    STRESS12_EVAL_SEED,
    TESTS,
    comparator_arms,
    decoded_subset,
    load_arm,
)
from proctor_eval.stress12_reading import parse_completion_12

OUT = ROOT / "STRESS12_SENSITIVITY.json"
LEVEL = 1 - ALPHA / TESTS
_FROZEN_SENSITIVITY12_SHA256 = {
    **_FROZEN_PROTOCOL12_SHA256,
    "STRESS12_CARD.json": "e3b1e256a351bc0f3e409c21f757c0a3c8be0d4cd832518f967e8a8b10517fc5",
}


def build() -> dict[str, Any]:
    """No-argument pinned frozen-byte regeneration of the sensitivity artifact."""
    return _build_for_frozen_bytes()


def _build_for_frozen_bytes() -> dict[str, Any]:
    verify_frozen_bytes(ROOT, _FROZEN_SENSITIVITY12_SHA256, "frozen sensitivity-1.2 evidence")
    card = strict_json_file(CARD, str(CARD))
    subset = decoded_subset(generate_stress(STRESS12_EVAL_SEED))
    clusters = [recipe_of(task) for task, _ in subset]
    arms = comparator_arms()
    tests: dict[str, Any] = {}
    for name in MODEL_ARMS:
        loaded = load_arm(
            ROOT / "evidence" / "stress12" / f"seed-{STRESS12_EVAL_SEED}" / name, subset
        )
        if loaded is None:
            raise SystemExit(f"{name}: the committed completions do not load")
        preds = [parse_completion_12(raw)[0] for raw in loaded[1]]
        for profile in PROFILES:
            key = f"h8_{name}_{profile}"
            registered = card["hypotheses"][key]
            model = _losses_for_frozen_bytes(subset, preds, profile)
            other = _losses_for_frozen_bytes(
                subset, predictions(subset, arms[registered["comparator"]]), profile
            )
            readings = second_readings(model, other, clusters, LEVEL)
            if abs(readings["t_interval"]["mean_of_cluster_means"] - registered["diff"]) > 1e-6:
                raise SystemExit(f"{key}: recomputed difference does not match the card")
            p_clears = registered["sign_flip_p"] < ALPHA / TESTS
            seeds = readings["bootstrap_other_seeds"]["outcomes"]
            loo = readings["leave_one_cluster_out"]["outcomes"]
            want = registered["outcome"]
            agree = {
                "bootstrap_at_every_other_seed": seeds == {want: sum(seeds.values())},
                "leave_one_recipe_out_every_run": loo == {want: sum(loo.values())},
                "observed_exceeds_minimum_detectable": abs(registered["diff"])
                >= registered["minimum_detectable_difference"],
                "sign_flip_p_below_corrected_alpha": p_clears,
                "t_interval": readings["t_interval"]["outcome"] == want,
            }
            tests[key] = {
                "agree_with_registered": agree,
                "registered": {
                    k: registered[k]
                    for k in (
                        "comparator",
                        "diff",
                        "hi",
                        "lo",
                        "minimum_detectable_difference",
                        "outcome",
                        "sign_flip_p",
                    )
                },
                "robust": want != "includes_zero" and all(agree.values()),
                "second_readings": readings,
            }
    return {
        "published": published(tests),
        "corrected_alpha": round(ALPHA / TESTS, 6),
        "interval_level": round(LEVEL, 6),
        "status": (
            "post hoc with respect to protocol 1.2; no registered verdict is changed. "
            "docs/DECISIONS.md 2026-12-04"
        ),
        "tests": tests,
    }


def published(tests: dict[str, Any]) -> dict[str, Any]:
    """The figures the README quotes, rounded from the blocks they come from."""
    out: dict[str, Any] = {
        "corrected_alpha": round(ALPHA / TESTS, 4),
        "tests": len(tests),
        "robust": sum(1 for test in tests.values() if test["robust"]),
    }
    for key, test in tests.items():
        readings = test["second_readings"]
        want = test["registered"]["outcome"]
        out[key] = {
            "bootstrap_seeds": readings["bootstrap_other_seeds"]["seeds"],
            "bootstrap_seeds_agreeing": readings["bootstrap_other_seeds"]["outcomes"].get(want, 0),
            "diff": round(test["registered"]["diff"], 2),
            "leave_one_out_runs": readings["leave_one_cluster_out"]["runs"],
            "leave_one_out_runs_agreeing": readings["leave_one_cluster_out"]["outcomes"].get(
                want, 0
            ),
            "minimum_detectable_difference": round(
                test["registered"]["minimum_detectable_difference"], 2
            ),
            "sign_flip_p": round(test["registered"]["sign_flip_p"], 4),
            "t_hi": round(readings["t_interval"]["hi"], 2),
            "t_lo": round(readings["t_interval"]["lo"], 2),
        }
    return out


def render(doc: dict[str, Any]) -> str:
    return json.dumps(doc, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="proctor_eval.sensitivity12")
    parser.add_argument("command", choices=("write", "check"))
    args = parser.parse_args(argv)
    text = render(build())
    if args.command == "write":
        OUT.write_text(text)
        print(f"wrote {OUT.name}")
        return
    if not OUT.is_file() or OUT.read_text() != text:
        raise SystemExit(f"{OUT.name} does not regenerate from the tree")
    print(f"{OUT.name} regenerates")


if __name__ == "__main__":
    main()
