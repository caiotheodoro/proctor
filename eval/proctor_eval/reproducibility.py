"""Clone-regeneration ledger for historical h4/judge evidence.

The writer records what a fresh clone cannot regenerate. It does not repair, rescore,
rewrite, or retire the historical card blocks; those are owner decisions.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from proctor_schema import MODEL_SEEDS

from proctor_eval.evidence import strict_json_file

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "REPRODUCIBILITY_LEDGER.json"
EVIDENCE_BASE_COMMIT = "82476a602f0b1e72b07de64357a18295a70eef80"
LATEST_HISTORICAL_GIT_TAG = "v0.1.0"


def canonical(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


def package_version(root: Path) -> str:
    data = tomllib.loads((root / "pyproject.toml").read_text())
    version = data.get("project", {}).get("version")
    if not isinstance(version, str):
        raise ValueError("pyproject.toml lacks a string project.version")
    return version


def h4_inputs() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for seed in MODEL_SEEDS:
        rows.extend(
            {
                "path": f"artifacts/train/seed-{seed}/{name}",
                "status": status,
                "role": role,
            }
            for name, status, role in (
                (
                    "manifest.json",
                    "absent_from_publication",
                    "training manifest required before the card can admit the seed",
                ),
                (
                    "test.completions.jsonl",
                    "never_retained",
                    "raw completions required to rescore the seed independently",
                ),
            )
        )
    return rows


def payload(root: Path = ROOT) -> dict[str, Any]:
    card = root / "MEASUREMENT_CARD.json"
    version = package_version(root)
    return {
        "schema": "proctor.reproducibility-ledger.v1",
        "evidence_base_commit": EVIDENCE_BASE_COMMIT,
        "historical_model_evidence": {
            "blocks": ["h4", "judge"],
            "card": "MEASUREMENT_CARD.json",
            "card_sha256": hashlib.sha256(card.read_bytes()).hexdigest(),
            "clone_regenerable": False,
            "cannot_regenerate": ["h4", "judge"],
            "can_regenerate_unrelated_model_free_blocks": [
                "flag_everything",
                "schema_only",
                "h1",
                "h2",
                "h3",
                "results.post_hoc",
            ],
            "reason": (
                "the historical input artifacts are not published and the raw completions "
                "needed for independent rescoring were not retained"
            ),
            "missing_inputs": [
                {
                    "path": "artifacts/judge/test.json",
                    "status": "absent_from_publication",
                    "role": "judge payload required before the card can admit the block",
                },
                {
                    "path": "artifacts/judge/test.completions.jsonl",
                    "status": "never_retained",
                    "role": "raw judge completions required for independent rescoring",
                },
                *h4_inputs(),
            ],
            "verification_boundary": (
                "the card's VERIFIED status records that the artifacts existed when the "
                "card was written; a fresh clone cannot inspect those artifacts"
            ),
            "permitted_resolution": (
                "owner publication of offline original bytes, or owner-approved formal "
                "retirement/downgrading; reconstruction or silent rewriting is not permitted"
            ),
        },
        "release_status": {
            "package_version": version,
            "latest_historical_git_tag": LATEST_HISTORICAL_GIT_TAG,
            "version_matches_latest_historical_tag": version
            == LATEST_HISTORICAL_GIT_TAG.removeprefix("v"),
            "status": "mismatch_disclosed",
            "action_taken": "none",
            "boundary": (
                "tagging, changing the package version, signing, and publication are owner "
                "decisions; this ledger is disclosure only"
            ),
        },
    }


def write(root: Path = ROOT) -> Path:
    out = root / OUT.name
    out.write_bytes(canonical(payload(root)))
    return out


def check(root: Path = ROOT) -> list[str]:
    out = root / OUT.name
    if not out.is_file():
        return [f"{OUT.name} is absent"]
    if out.read_bytes() != canonical(payload(root)):
        return [f"{OUT.name} does not regenerate byte for byte"]
    got = strict_json_file(out, str(out))
    failures = []
    if got["historical_model_evidence"]["clone_regenerable"] is not False:
        failures.append("historical model evidence must remain clone_regenerable false")
    release = got["release_status"]
    if release["package_version"] == release["latest_historical_git_tag"].removeprefix("v"):
        failures.append("release mismatch ledger no longer matches the package/tag pair")
    if release["action_taken"] != "none":
        failures.append("the autonomous ledger must not record a release action")
    return failures


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    command = args[0] if args else "check"
    if command == "write":
        print(write())
        return 0
    if command == "check":
        failures = check()
        for failure in failures:
            print(f"reproducibility: {failure}", file=sys.stderr)
        if failures:
            return 1
        print("reproducibility: ledger regenerates and boundaries hold")
        return 0
    print("usage: python -m proctor_eval.reproducibility [check|write]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
