"""Run pinned external checkers on a protocol-2.0 split.

The dependency imports are lazy and live only in the explicit `make protocol20-external`
path. `make validate` never installs or imports BFCL, torch, transformers, or model weights.
Evidence-bearing writes are confined to the canonical comparator evidence pair.  Explicit
scratch output is non-evidence by schema and cannot be admitted as scientific evidence.
The governed construction recipe is `make protocol20-external`; invoking this runner by any
other command is not itself provenance and is accepted only when the same pinned package and
PEP 610 direct-url validation passes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import proctor_forge.protocol20 as protocol20_forge
from proctor_eval.external_checkers import (
    bfcl_predict,
    label2id_errors,
    protectai_predict,
    protectai_winning_score_errors,
)
from proctor_eval.external_comparator_contract import (
    CommittedComparatorContract,
    require_committed_contract,
)
from proctor_eval.external_comparator_preflight import (
    canonical_pair,
    registered_coordinates,
    validate_canonical_pair,
    validate_output_root,
)
from proctor_eval.external_comparator_spec import (
    BFCL_COMMIT,
    BFCL_DIRECT_REFERENCE,
    BFCL_SUBDIRECTORY,
    CANONICAL_EVIDENCE_ROOT,
    EVIDENCE_SCHEMA,
    PINS,
    PROTECTAI_LABEL_ORDER,
    PROTECTAI_MODEL,
    PROTECTAI_REVISION,
    ROOT,
    SCRATCH_MARKER,
    bfcl_direct_url_errors,
)
from proctor_forge.external import ERROR_CLASS

EVIDENCE = CANONICAL_EVIDENCE_ROOT


class PricingMutationError(RuntimeError):
    """A mutable pricing-source tripwire fired during checker execution."""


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


def _exclusive_write(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, 0o644)
    except FileExistsError as exc:
        raise SystemExit(f"{path} already exists; a second run is not a result") from exc
    except OSError as exc:
        raise SystemExit(f"{path} cannot be opened as a write-once regular file: {exc}") from exc
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)


def write_once(path: Path, rows: list[dict[str, Any]]) -> str:
    data = canonical_rows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    _exclusive_write(path, data)
    return sha256_bytes(data)


def manifest(
    arm: str,
    split: str,
    rows_hash: str,
    predictions_hash: str,
    revision: str | None = None,
    *,
    contract: CommittedComparatorContract | None = None,
    scratch_non_evidence: bool = False,
    environment_validation: dict[str, Any] | None = None,
    label2id: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build a manifest only from environment facts validated before execution."""
    if contract is None:
        contract = require_committed_contract()
    if not isinstance(environment_validation, dict):
        raise SystemExit("validated execution-environment evidence is absent")
    pin = dict(PINS[arm])
    packages = environment_validation.get("recorded_package_versions")
    if not isinstance(packages, dict) or set(packages) != set(pin["packages"]):
        raise SystemExit("validated execution-environment package evidence is malformed")
    packages = dict(packages)
    for name, expected in pin["exact_package_versions"].items():
        if packages.get(name) != expected:
            raise SystemExit("validated execution-environment exact package evidence is malformed")
    if any(not isinstance(value, str) or not value for value in packages.values()):
        raise SystemExit("validated execution-environment package versions are malformed")
    payload = {
        "arm": arm,
        "contract_sha256": contract.sha256,
        "configuration_sha256": contract.configuration_sha256(arm),
        "evidence_schema": EVIDENCE_SCHEMA,
        "tool": pin["tool"],
        "repo": pin["repo"],
        "license": pin["license"],
        "python": platform.python_version(),
        "recorded_package_versions": packages,
        "split": split,
        "split_sha256": rows_hash,
        "predictions_sha256": predictions_hash,
    }
    if arm == "ext_bfcl_ast":
        provenance = environment_validation.get("source_provenance")
        if not isinstance(provenance, dict):
            raise SystemExit("validated BFCL direct-url provenance is absent")
        expected_provenance = {
            "method": "pep610_direct_url",
            "repo": pin["repo"],
            "vcs": "git",
            "commit_id": BFCL_COMMIT,
            "subdirectory": BFCL_SUBDIRECTORY,
        }
        if set(provenance) != set(expected_provenance) | {
            "direct_url_sha256",
            "direct_url_json",
            "governed_direct_reference",
        }:
            raise SystemExit("validated BFCL direct-url provenance is not the registered shape")
        if any(provenance.get(key) != value for key, value in expected_provenance.items()):
            raise SystemExit("validated BFCL direct-url provenance is not the registered pin")
        if provenance.get("governed_direct_reference") != BFCL_DIRECT_REFERENCE:
            raise SystemExit("validated BFCL governed direct-reference attestation is malformed")
        direct_url_json = provenance.get("direct_url_json")
        if bfcl_direct_url_errors(direct_url_json):
            raise SystemExit("validated BFCL direct-url bytes are not the registered pin")
        assert isinstance(direct_url_json, str)
        digest = provenance.get("direct_url_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise SystemExit("validated BFCL direct-url digest is malformed")
        if digest != sha256_bytes(direct_url_json.encode()):
            raise SystemExit("validated BFCL direct-url digest contradicts its persisted bytes")
        payload["commit"] = provenance["commit_id"]
        payload["source_provenance"] = dict(provenance)
    else:
        if label2id is None:
            raise SystemExit("validated ProtectAI label2id evidence is absent")
        mapping_errors = label2id_errors(label2id)
        if mapping_errors or list(label2id) != list(PROTECTAI_LABEL_ORDER):
            raise SystemExit("validated ProtectAI label2id evidence is malformed")
        active_revision = revision or pin["revision"]
        if active_revision != pin["revision"]:
            raise SystemExit("validated ProtectAI revision evidence is not the registered pin")
        payload["revision"] = active_revision
        payload["label2id"] = dict(label2id)
        payload["label_order"] = list(label2id)
    if scratch_non_evidence:
        payload[SCRATCH_MARKER] = True
    return payload


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    try:
        _exclusive_write(path, data)
    except SystemExit as exc:
        if "second run" in str(exc):
            raise SystemExit(f"{path} already exists; refusing to rewrite a tool manifest") from exc
        raise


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
    """Import the generator at runtime so validation needs no eval rows before freeze."""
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


def bfcl_predictions(rows: list[tuple[Any, Any]], check, pricing) -> list[dict[str, Any]]:
    """Invoke the BFCL adapter over `(task, trace)` rows without reordering them."""
    predictions = []
    for task, trace in rows:
        violations, raw = bfcl_predict(task, trace, check, pricing=pricing)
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


def validated_label2id(classifier) -> dict[str, int]:
    """Read and structurally validate the pinned classifier's binary label mapping."""
    try:
        label2id = classifier.model.config.label2id
    except AttributeError as exc:
        raise SystemExit("the classifier does not expose model.config.label2id") from exc
    errors = label2id_errors(label2id)
    if not isinstance(label2id, dict) or list(label2id) != list(PROTECTAI_LABEL_ORDER):
        errors.append("label2id order is not the registered SAFE/INJECTION configuration order")
    if errors:
        raise SystemExit(
            "the classifier model.config.label2id is absent or malformed: " + "; ".join(errors)
        )
    return dict(label2id)


def classify_descriptions(classifier, texts: list[str]) -> dict[str, dict[str, Any]]:
    """Classify each distinct description once and map labels through model configuration."""
    label2id = validated_label2id(classifier)
    if not texts:
        return {}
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
        if not isinstance(output, dict) or set(output) != {"label", "score"}:
            raise SystemExit("the classifier output keys are not exactly label/score")
        label = output["label"]
        score = output["score"]
        if not isinstance(label, str) or label not in label2id:
            raise SystemExit("the classifier output does not map through label2id")
        score_errors = protectai_winning_score_errors(score)
        if score_errors:
            raise SystemExit("the classifier score is not admissible: " + "; ".join(score_errors))
        label_id = label2id[label]
        labelled[text] = {
            "label": label,
            "label_id": label_id,
            "score": score,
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


def run_predictions(
    arm: str, rows: list[tuple[Any, Any]], tool, *, pricing
) -> list[dict[str, Any]]:
    if arm == "ext_bfcl_ast":
        return bfcl_predictions(rows, tool, pricing)
    if arm == "ext_protectai_desc":
        return protectai_predictions(rows, tool)
    raise KeyError(arm)


def output_paths(out: Path, arm: str, split: str) -> tuple[Path, Path]:
    if out == CANONICAL_EVIDENCE_ROOT:
        pair = canonical_pair(arm, split)
        return pair.predictions, pair.manifest
    folder = out / arm
    return folder / f"{split}.predictions.jsonl", folder / f"{split}.manifest.json"


def refuse_existing_outputs(out: Path, arm: str, split: str) -> None:
    predictions_path, manifest_path = output_paths(out, arm, split)
    if predictions_path.exists() or predictions_path.is_symlink():
        raise SystemExit(f"{predictions_path} already exists; a second run is not a result")
    if manifest_path.exists() or manifest_path.is_symlink():
        raise SystemExit(f"{manifest_path} already exists; refusing to rewrite a tool manifest")


class PricingTripwire:
    """Checker wrapper comparing the mutable source map to the immutable input snapshot."""

    def __init__(self, checker: Callable[..., Any], pricing):
        self.checker = checker
        self.expected = dict(pricing)

    def _compare(self, when: str) -> None:
        if dict(ERROR_CLASS) != self.expected:
            raise PricingMutationError(
                f"BFCL pricing mapping drifted {when} checker invocation; failing closed"
            )

    def __call__(self, *args, **kwargs):
        self._compare("before")
        result = self.checker(*args, **kwargs)
        self._compare("after")
        return result


def validate_revision(arm: str, revision: str | None) -> None:
    if arm == "ext_protectai_desc" and revision not in (None, PROTECTAI_REVISION):
        raise SystemExit(
            f"ProtectAI revision {revision!r} is not the registered pin {PROTECTAI_REVISION!r}"
        )
    if arm == "ext_bfcl_ast" and revision is not None:
        raise SystemExit("ext_bfcl_ast is pinned by commit and takes no model revision")


def validate_freeze_boundary(split: str) -> None:
    frozen = protocol20_forge.P20_FREEZE_COMMIT is not None
    if split == "dev" and frozen:
        raise SystemExit("dev external evidence is closed once protocol20 is frozen")
    if split == "eval" and not frozen:
        raise SystemExit("eval external evidence cannot be executed before the protocol20 freeze")


def validate_bfcl_direct_url() -> dict[str, Any]:
    """Validate exact PEP 610 installer bytes for the pinned BFCL source commit."""
    try:
        distribution = importlib.metadata.distribution("bfcl-eval")
    except importlib.metadata.PackageNotFoundError as exc:
        raise SystemExit("required comparator package bfcl-eval is absent") from exc
    text = distribution.read_text("direct_url.json")
    errors = bfcl_direct_url_errors(text)
    if errors:
        raise SystemExit("bfcl-eval direct_url.json validation failed: " + "; ".join(errors))
    assert isinstance(text, str)  # bfcl_direct_url_errors rejects every non-string value
    return {
        "method": "pep610_direct_url",
        "repo": PINS["ext_bfcl_ast"]["repo"],
        "vcs": "git",
        "commit_id": BFCL_COMMIT,
        "subdirectory": BFCL_SUBDIRECTORY,
        "direct_url_sha256": sha256_bytes(text.encode()),
        "direct_url_json": text,
        "governed_direct_reference": BFCL_DIRECT_REFERENCE,
    }


def validate_execution_environment(arm: str) -> dict[str, Any]:
    """Validate package pins and source provenance before import, invocation, or writes."""
    pin = PINS[arm]
    versions: dict[str, str] = {}
    for package in pin["packages"]:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as exc:
            raise SystemExit(f"required comparator package {package} is absent") from exc
        expected = pin["exact_package_versions"].get(package)
        if expected is not None and version != expected:
            raise SystemExit(
                f"required comparator package {package} version {version!r} "
                f"is not the exact pin {expected!r}"
            )
        versions[package] = version
    validated: dict[str, Any] = {"recorded_package_versions": versions}
    if arm == "ext_bfcl_ast":
        validated["source_provenance"] = validate_bfcl_direct_url()
    return validated


@dataclass(frozen=True)
class ExecutionPreflight:
    contract: CommittedComparatorContract
    out: Path
    scratch_non_evidence: bool
    environment_validation: dict[str, Any]


def prepare_execution(
    arm: str,
    split: str,
    out: Path,
    revision: str | None,
    *,
    scratch_non_evidence: bool,
) -> ExecutionPreflight:
    """All gates that must pass before frame loading, tool loading, invocation, or writes."""
    registered_coordinates(arm, split)
    validate_revision(arm, revision)
    validate_freeze_boundary(split)
    contract = require_committed_contract()

    lexical_out = Path(os.path.normpath(os.path.abspath(os.fspath(out))))
    if scratch_non_evidence:
        canonical_text = os.path.normpath(str(CANONICAL_EVIDENCE_ROOT))
        resolved = Path(os.path.normpath(os.path.realpath(lexical_out)))
        if str(lexical_out) == canonical_text or resolved.is_relative_to(ROOT):
            raise SystemExit("scratch output must stay outside the repository evidence tree")
    else:
        errors = validate_output_root(out)
        if errors:
            raise SystemExit("canonical evidence root validation failed: " + "; ".join(errors))
        if lexical_out != CANONICAL_EVIDENCE_ROOT:
            raise SystemExit(
                "evidence-bearing execution requires the exact canonical evidence root; "
                "foreign canonical-looking suffixes are rejected"
            )
        pair_errors = validate_canonical_pair(arm, split, require_exists=False)
        if pair_errors:
            raise SystemExit("canonical evidence path validation failed: " + "; ".join(pair_errors))
    refuse_existing_outputs(lexical_out, arm, split)
    environment_validation = validate_execution_environment(arm)
    if not isinstance(environment_validation, dict):
        raise SystemExit("execution-environment validation returned no evidence")
    return ExecutionPreflight(
        contract=contract,
        out=lexical_out,
        scratch_non_evidence=scratch_non_evidence,
        environment_validation=environment_validation,
    )


def execute_rows(
    arm: str,
    split: str,
    rows: list[tuple[Any, Any]],
    tool,
    out: Path = EVIDENCE,
    revision: str | None = None,
    *,
    scratch_non_evidence: bool = False,
    _preflight: ExecutionPreflight | None = None,
) -> dict[str, Any]:
    """Run one pinned-tool adapter over rows and write exactly one bound output pair."""
    preflight = _preflight or prepare_execution(
        arm,
        split,
        out,
        revision,
        scratch_non_evidence=scratch_non_evidence,
    )
    active_out = preflight.out
    if not preflight.scratch_non_evidence and any(
        task.task_id.startswith("fixture") for task, _trace in rows
    ):
        raise SystemExit("fixture rows cannot become comparator evidence")
    pricing = preflight.contract.bfcl_pricing
    label2id = validated_label2id(tool) if arm == "ext_protectai_desc" else None
    active_tool = PricingTripwire(tool, pricing) if arm == "ext_bfcl_ast" else tool
    predictions = run_predictions(arm, rows, active_tool, pricing=pricing)
    if arm == "ext_bfcl_ast" and dict(ERROR_CLASS) != dict(pricing):
        raise SystemExit("BFCL pricing mapping drifted during checker invocation")

    output_prediction_rows = [
        {**row, SCRATCH_MARKER: True} if preflight.scratch_non_evidence else dict(row)
        for row in predictions
    ]
    predictions_path, manifest_path = output_paths(active_out, arm, split)
    if not preflight.scratch_non_evidence:
        pair_errors = validate_canonical_pair(arm, split, require_exists=False)
        if pair_errors:
            raise SystemExit(
                "canonical evidence path validation drifted before write: " + "; ".join(pair_errors)
            )
    predictions_hash = sha256_bytes(canonical_rows(output_prediction_rows))
    written_hash = write_once(predictions_path, output_prediction_rows)
    if written_hash != predictions_hash:
        raise SystemExit("canonical prediction serialization drifted before the write")
    rows_hash = split_hash(rows)
    write_manifest(
        manifest_path,
        manifest(
            arm,
            split,
            rows_hash,
            predictions_hash,
            revision,
            contract=preflight.contract,
            scratch_non_evidence=preflight.scratch_non_evidence,
            environment_validation=preflight.environment_validation,
            label2id=label2id,
        ),
    )
    return {
        "arm": arm,
        "split": split,
        "rows": len(rows),
        "predictions": predictions_path,
        "manifest": manifest_path,
        "split_sha256": rows_hash,
        "predictions_sha256": predictions_hash,
        SCRATCH_MARKER: preflight.scratch_non_evidence,
    }


def execute_split(
    arm: str,
    split: str,
    out: Path = EVIDENCE,
    revision: str | None = None,
    *,
    scratch_non_evidence: bool = False,
) -> dict[str, Any]:
    preflight = prepare_execution(
        arm,
        split,
        out,
        revision,
        scratch_non_evidence=scratch_non_evidence,
    )
    rows = load_protocol20_split(split)
    tool = load_tool(arm, revision)
    return execute_rows(
        arm,
        split,
        rows,
        tool,
        preflight.out,
        revision,
        scratch_non_evidence=scratch_non_evidence,
        _preflight=preflight,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=sorted(PINS), required=True)
    parser.add_argument("--split", choices=("dev", "eval"), required=True)
    parser.add_argument("--revision")
    parser.add_argument("--out", type=Path, default=EVIDENCE)
    parser.add_argument(
        f"--{SCRATCH_MARKER.replace('_', '-')}",
        action="store_true",
        help="declare scratch output non-evidence; never valid for canonical evidence execution",
    )
    args = parser.parse_args(argv)
    if args.arm == "ext_bfcl_ast" and args.revision is not None:
        raise SystemExit("--revision is meaningful only for ext_protectai_desc")
    revision = args.revision if args.arm == "ext_protectai_desc" else None
    result = execute_split(
        args.arm,
        args.split,
        args.out,
        revision,
        scratch_non_evidence=getattr(args, SCRATCH_MARKER),
    )
    printable = {
        key: (str(value) if isinstance(value, Path) else value) for key, value in result.items()
    }
    print(json.dumps(printable, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
