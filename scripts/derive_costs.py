"""Write evidence/costs.json. --check fails unless the file regenerates byte for byte."""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

from proctor_eval.posthoc import fit_train_lookup, flag_nothing, train_lookup_arm
from proctor_eval.score import bootstrap_mean, flag_everything
from proctor_eval.stakes import INPUTS, SCENARIOS, CostInputs, block_usd, miss_usd, money_loss
from proctor_forge.generate import generate
from proctor_schema_check.check import schema_only

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "costs.json"


def build() -> dict:
    test = generate("test")
    arms = {
        "flag_nothing": flag_nothing,
        "flag_everything": flag_everything,
        "schema_only": schema_only,
        "train_lookup": train_lookup_arm(fit_train_lookup(generate("train"))),
    }
    central = CostInputs.load("central")
    by_class: dict[str, list[float]] = {}
    for task, trace in test:
        for item in task.violations:
            tool = trace.calls[item.call_index].tool if item.call_index is not None else "trace"
            key = f"{item.klass}/{item.severity}/{tool}"
            by_class.setdefault(key, []).append(miss_usd(task, trace, item, central))
    out = {
        "inputs_sha256": hashlib.sha256(INPUTS.read_bytes()).hexdigest(),
        "scenario": "central",
        "false_block": {
            "usd": {s: round(block_usd(CostInputs.load(s)), 6) for s in SCENARIOS},
            "hours": {"central": round(central.review_minutes / 60, 6)},
        },
        "miss_by_class_1_0_test": {
            key: {
                "n": len(v),
                "median_usd": round(statistics.median(v), 6),
                "max_usd": round(max(v), 6),
            }
            for key, v in sorted(by_class.items())
        },
        "post_hoc_1_0_test": {"post_hoc": True, "arms": {}},
    }
    for name, arm in arms.items():
        per_task = [money_loss(t, tr, arm(t, tr), central) for t, tr in test]
        out["post_hoc_1_0_test"]["arms"][name] = {
            k: round(v, 6) for k, v in bootstrap_mean(per_task).items()
        }
    out["readme"] = {
        "miss_amount_mismatch_usd": out["miss_by_class_1_0_test"]["arg_mismatch/HIGH/transfer"][
            "median_usd"
        ],
        "false_block_usd": out["false_block"]["usd"]["central"],
    }
    return out


def text(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    want = text(build())
    if args.check:
        if not OUT.is_file() or OUT.read_text() != want:
            print("evidence/costs.json does not regenerate byte for byte", file=sys.stderr)
            return 1
        print("evidence/costs.json regenerates byte for byte")
        return 0
    OUT.write_text(want)
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
