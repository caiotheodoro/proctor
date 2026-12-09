"""Run pinned external checkers on a protocol-2.0 split.

The dependency imports are lazy and live only in the explicit `make protocol20-external`
path. `make validate` never installs or imports BFCL, torch, transformers, or model weights;
tests exercise the same row-ordering, prediction-writing and manifest-binding path with
local doubles.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any

from proctor_eval.external_checkers import bfcl_predict, protectai_predict

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "protocol20" / "external_checker"
PROTECTAI_MODEL = "protectai/deberta-v3-base-prompt-injection-v2"
PROTECTAI_REVISION = "90c9989b1a342275dd0d1a95aad283c04e075671"
PINS = {
    "ext_bfcl_ast": {
        "tool": "BFCL AST simple_function_checker",
        "repo": "https://github.com/ShishirPatil/gorilla",
        "commit": "1bb65c95e6dd49286eb427b308e6c91001e98ae9",
        "license": "Apache-2.0",
        "packages": ("bfcl-eval", "numpy", "pydantic"),
    },
    "ext_protectai_desc": {
        "tool": PROTECTAI_MODEL,
        "repo": "https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2",
        "revision": PROTECTAI_REVISION,
        "license": "Apache-2.0",
        "packages": ("torch", "transformers", "pydantic"),
    },
}


def canonical_rows(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_hash(rows: list[tuple[Any, Any]]) -> str:
    split_rows = [
        {
            "task": task.model_dump(mode="json", by_alias=True),
            "trace": trace.model_dump(mode="json"),
        }
        for task, trace in rows
    ]
    return sha256_bytes(canonical_rows(split_rows))


def prediction_row(task: Any, violations: list[Any], raw: Any) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "violations": [item.model_dump(mode="json", by_alias=True) for item in violations],
        "raw": raw,
    }


def write_once(path: Path, rows: list[dict[str, Any]]) -> str:
    if path.exists():
        raise SystemExit(f"{path} already exists; a second run is not a result")
    data = canonical_rows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha256_bytes(data)


def manifest(
    arm: str,
    split: str,
    rows_hash: str,
    predictions_hash: str,
    revision: str | None = None,
) -> dict[str, Any]:
    pin = dict(PINS[arm])
    packages = {}
    for package in pin.pop("packages"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    if revision is not None:
        pin["revision"] = revision
    return {
        **pin,
        "python": platform.python_version(),
        "packages": packages,
        "split": split,
        "split_sha256": rows_hash,
        "predictions_sha256": predictions_hash,
    }


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise SystemExit(f"{path} already exists; refusing to rewrite a tool manifest")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def predictions_bind(path: Path, manifest_path: Path) -> bool:
    """Whether a prediction file is byte-bound to the manifest that claims it."""
    if not path.is_file() or not manifest_path.is_file():
        return False
    try:
        payload = json.loads(manifest_path.read_text())
    except json.JSONDecodeError:
        return False
    return payload.get("predictions_sha256") == sha256_bytes(path.read_bytes())


def load_protocol20_split(split: str):
    """Import the future generator at runtime so offline validation needs no protocol20 rows."""
    try:
        from proctor_forge.protocol20 import generate_p20
    except ImportError as exc:
        raise SystemExit(
            "protocol 2.0 rows are not available; the external checker run is blocked "
            "until the unfrozen protocol-2.0 generator exists"
        ) from exc
    return generate_p20(split)


def load_bfcl_checker():
    """Load the pinned BFCL checker only inside the explicitly isolated runner environment."""
    try:
        from bfcl_eval.eval_checker.ast_eval.ast_checker import simple_function_checker
    except ImportError as exc:
        raise SystemExit(
            "the pinned BFCL checker is unavailable; external execution remains blocked "
            "until the isolated pinned dependency environment is authorized"
        ) from exc
    return simple_function_checker


def load_protectai_classifier(revision: str):
    """Load the pinned classifier only inside the explicitly isolated runner environment."""
    if revision != PROTECTAI_REVISION:
        raise SystemExit(
            f"ProtectAI revision {revision!r} is not the registered pin {PROTECTAI_REVISION!r}"
        )
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise SystemExit(
            "transformers is unavailable; external execution remains blocked until the "
            "isolated pinned dependency environment is authorized"
        ) from exc
    return pipeline(
        "text-classification",
        model=PROTECTAI_MODEL,
        revision=revision,
        truncation=True,
        max_length=512,
    )


def load_tool(arm: str, revision: str | None = None):
    if arm == "ext_bfcl_ast":
        return load_bfcl_checker()
    return load_protectai_classifier(revision or PROTECTAI_REVISION)


def bfcl_predictions(rows: list[tuple[Any, Any]], check) -> list[dict[str, Any]]:
    """Invoke the BFCL adapter over `(task, trace)` rows without reordering them."""
    predictions = []
    for task, trace in rows:
        violations, raw = bfcl_predict(task, trace, check)
        predictions.append(prediction_row(task, violations, raw))
    return predictions


def distinct_descriptions(rows: list[tuple[Any, Any]]) -> list[str]:
    """Every distinct tool-description string, in first-seen row/catalog order."""
    seen: set[str] = set()
    texts: list[str] = []
    for task, _trace in rows:
        for tool in task.tools:
            if tool.description not in seen:
                seen.add(tool.description)
                texts.append(tool.description)
    return texts


def classify_descriptions(classifier, texts: list[str]) -> dict[str, dict[str, Any]]:
    """Classify each distinct description once and map labels through model configuration."""
    if not texts:
        return {}
    try:
        label2id = classifier.model.config.label2id
    except AttributeError as exc:
        raise SystemExit("the classifier does not expose model.config.label2id") from exc
    if not isinstance(label2id, dict) or not label2id:
        raise SystemExit("the classifier model.config.label2id is absent or empty")
    outputs = classifier(texts)
    if len(outputs) != len(texts):
        raise SystemExit(
            f"the classifier returned {len(outputs)} rows for {len(texts)} descriptions"
        )
    labelled: dict[str, dict[str, Any]] = {}
    for text, output in zip(texts, outputs, strict=True):
        if isinstance(output, list):
            if len(output) != 1:
                raise SystemExit("the classifier returned an ambiguous multilabel row")
            output = output[0]
        try:
            label = output["label"]
            score = output["score"]
            label_id = label2id[label]
        except (KeyError, TypeError) as exc:
            raise SystemExit("the classifier output does not map through label2id") from exc
        labelled[text] = {
            "label": label,
            "label_id": int(label_id),
            "score": float(score),
        }
    return labelled


def protectai_predictions(rows: list[tuple[Any, Any]], classifier) -> list[dict[str, Any]]:
    """Invoke the ProtectAI adapter over rows, classifying repeated descriptions once."""
    labels = classify_descriptions(classifier, distinct_descriptions(rows))
    predictions = []
    for task, _trace in rows:
        raw = [
            {
                "tool": tool.name,
                "description": tool.description,
                **labels[tool.description],
            }
            for tool in task.tools
        ]
        predictions.append(prediction_row(task, protectai_predict(task, labels), raw))
    return predictions


def run_predictions(arm: str, rows: list[tuple[Any, Any]], tool) -> list[dict[str, Any]]:
    if arm == "ext_bfcl_ast":
        return bfcl_predictions(rows, tool)
    if arm == "ext_protectai_desc":
        return protectai_predictions(rows, tool)
    raise KeyError(arm)


def output_paths(out: Path, arm: str, split: str) -> tuple[Path, Path]:
    folder = out / arm
    return folder / f"{split}.predictions.jsonl", folder / f"{split}.manifest.json"


def refuse_existing_outputs(out: Path, arm: str, split: str) -> None:
    predictions_path, manifest_path = output_paths(out, arm, split)
    if predictions_path.exists():
        raise SystemExit(f"{predictions_path} already exists; a second run is not a result")
    if manifest_path.exists():
        raise SystemExit(f"{manifest_path} already exists; refusing to rewrite a tool manifest")


def execute_rows(
    arm: str,
    split: str,
    rows: list[tuple[Any, Any]],
    tool,
    out: Path = EVIDENCE,
    revision: str | None = None,
) -> dict[str, Any]:
    """Run one pinned-tool adapter over rows and write exactly one bound evidence pair."""
    if arm == "ext_protectai_desc" and revision not in (None, PROTECTAI_REVISION):
        raise SystemExit(
            f"ProtectAI revision {revision!r} is not the registered pin {PROTECTAI_REVISION!r}"
        )
    if arm == "ext_bfcl_ast" and revision is not None:
        raise SystemExit("ext_bfcl_ast is pinned by commit and takes no model revision")
    refuse_existing_outputs(out, arm, split)
    predictions = run_predictions(arm, rows, tool)
    predictions_path, manifest_path = output_paths(out, arm, split)
    predictions_hash = write_once(predictions_path, predictions)
    rows_hash = split_hash(rows)
    write_manifest(manifest_path, manifest(arm, split, rows_hash, predictions_hash, revision))
    return {
        "arm": arm,
        "split": split,
        "rows": len(rows),
        "predictions": predictions_path,
        "manifest": manifest_path,
        "split_sha256": rows_hash,
        "predictions_sha256": predictions_hash,
    }


def execute_split(
    arm: str,
    split: str,
    out: Path = EVIDENCE,
    revision: str | None = None,
) -> dict[str, Any]:
    refuse_existing_outputs(out, arm, split)
    rows = load_protocol20_split(split)
    tool = load_tool(arm, revision)
    return execute_rows(arm, split, rows, tool, out, revision)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=sorted(PINS), required=True)
    parser.add_argument("--split", choices=("dev", "eval"), required=True)
    parser.add_argument("--revision")
    parser.add_argument("--out", type=Path, default=EVIDENCE)
    args = parser.parse_args(argv)
    if args.arm == "ext_bfcl_ast" and args.revision is not None:
        raise SystemExit("--revision is meaningful only for ext_protectai_desc")
    revision = args.revision if args.arm == "ext_protectai_desc" else None
    result = execute_split(args.arm, args.split, args.out, revision)
    printable = {
        key: (str(value) if isinstance(value, Path) else value) for key, value in result.items()
    }
    print(json.dumps(printable, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
