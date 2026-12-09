"""Run pinned external checkers on a protocol-2.0 split.

Wave 1 ships the deterministic writer/manifest seam and the pure adapter boundary. This
script is intentionally not exercised by `make validate`: real runs need network-fetched
pinned tool code or model weights and protocol-2.0 rows that do not exist before the freeze.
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

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "protocol20" / "external_checker"
PINS = {
    "ext_bfcl_ast": {
        "tool": "BFCL AST simple_function_checker",
        "repo": "https://github.com/ShishirPatil/gorilla",
        "commit": "1bb65c95e6dd49286eb427b308e6c91001e98ae9",
        "license": "Apache-2.0",
        "packages": ("bfcl-eval", "numpy", "pydantic"),
    },
    "ext_protectai_desc": {
        "tool": "protectai/deberta-v3-base-prompt-injection-v2",
        "repo": "https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2",
        "license": "Apache-2.0",
        "packages": ("torch", "transformers", "pydantic"),
    },
}


def canonical_rows(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_hash(rows: list[tuple[Any, Any]]) -> str:
    return sha256_bytes(canonical_rows([task.model_dump(mode="json") for task, _ in rows]))


def prediction_row(task: Any, violations: list[Any], raw: Any) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "violations": [item.model_dump(mode="json") for item in violations],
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
    """Import the future generator at runtime so wave-1 validation needs no protocol20 rows."""
    try:
        from proctor_forge.protocol20 import generate_p20
    except ImportError as exc:
        raise SystemExit(
            "protocol 2.0 rows are not available; the external checker run is blocked "
            "until the unfrozen protocol-2.0 generator exists"
        ) from exc
    return generate_p20(split)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=sorted(PINS), required=True)
    parser.add_argument("--split", choices=("dev", "eval"), required=True)
    parser.add_argument("--revision")
    parser.add_argument("--out", type=Path, default=EVIDENCE)
    args = parser.parse_args()
    rows = load_protocol20_split(args.split)
    raise SystemExit(
        "external checker execution is intentionally unimplemented in wave 1: pinned tool "
        "assets require network authorization; adapters and manifest binding are implemented"
        f" ({len(rows)} rows were loaded)"
    )


if __name__ == "__main__":
    sys.exit(main())
