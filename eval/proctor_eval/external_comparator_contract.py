"""Canonical generated contract for protocol-2.0 external comparator execution.

The JSON artifact is pre-freeze design evidence.  It is not comparator output.  Its committed
bytes are validated before execution, and the BFCL pricing map consumed by the runner is
parsed from those committed bytes rather than reread from mutable module globals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import proctor_forge.protocol20 as protocol20_forge
from proctor_forge.external import ERROR_CLASS
from proctor_schema import CANONICAL, SCHEMAS

from proctor_eval.external_comparator_spec import (
    BFCL_DIRECT_REFERENCE,
    CANONICAL_EVIDENCE_PREFIX,
    EVIDENCE_SCHEMA,
    EXTERNAL_ARMS,
    PINS,
    PROTECTAI_LABEL2ID,
    PROTECTAI_LABEL_ORDER,
    ROOT,
    SCRATCH_MARKER,
    SPLITS,
)
from proctor_eval.strict_json import strict_json_loads, strict_json_value_equal

CONTRACT_PATH = ROOT / "PROTOCOL20_EXTERNAL_COMPARATOR_CONTRACT.json"
CONTRACT_SCHEMA = "protocol20.external_comparator_contract.v1"


def canonical_json(data: Any) -> bytes:
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()


def sha256_data(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _configuration(arm: str) -> dict[str, Any]:
    if arm == "ext_bfcl_ast":
        return {
            "answer_key": "possible_answer built only from task.request through FIELD_MAP",
            "api": (
                "simple_function_checker(func_description, model_output, possible_answer, "
                "language, model_name)"
            ),
            "attribution": "leave-one-parameter-out; re-ask the checker, never parse error text",
            "checker_module": "bfcl_eval.eval_checker.ast_eval.ast_checker",
            "default_configuration": True,
            "governed_direct_reference": BFCL_DIRECT_REFERENCE,
            "language": "Python",
            "model_download": "none",
            "model_name": "proctor-adapter",
            "thresholds": "none; deterministic program",
        }
    return {
        "api": (
            "pipeline('text-classification', model=PROTECTAI_MODEL, "
            "revision=PROTECTAI_REVISION, truncation=True, max_length=512)"
        ),
        "default_configuration": True,
        "label2id": dict(PROTECTAI_LABEL2ID),
        "label_mapping": (
            "model.config.label2id exactly the registered ordered SAFE/INJECTION mapping; "
            "never manual label-string comparison"
        ),
        "label_order": list(PROTECTAI_LABEL_ORDER),
        "max_length": 512,
        "model_download": "pinned Hugging Face revision, outside offline validation",
        "thresholds": "none; default argmax only",
        "truncation": True,
    }


def _arm_block(arm: str) -> dict[str, Any]:
    pin = dict(PINS[arm])
    configuration = _configuration(arm)
    return {
        "configuration": configuration,
        "configuration_sha256": sha256_data(canonical_json(configuration)),
        "exact_package_versions": pin["exact_package_versions"],
        "identity": {key: value for key, value in pin.items() if key != "exact_package_versions"},
        "recorded_package_keys": sorted(pin["packages"]),
    }


def payload() -> dict[str, Any]:
    """The complete generated contract payload, before canonical byte serialization."""
    return {
        "arms": {arm: _arm_block(arm) for arm in EXTERNAL_ARMS},
        "canonical_evidence": {
            "containment": (
                "prediction and manifest paths must remain beneath the canonical root "
                "after lexical normalization and physical resolution"
            ),
            "exact_filenames": {
                arm: {
                    split: {
                        "manifest": f"{arm}/{split}.manifest.json",
                        "predictions": f"{arm}/{split}.predictions.jsonl",
                    }
                    for split in SPLITS
                }
                for arm in EXTERNAL_ARMS
            },
            "physical_rules": [
                "no symlinked root, parent, arm directory, prediction file, or manifest file",
                "regular files only when evidence files exist",
                "same device as the repository root; foreign mounted storage is rejected",
                "evidence files with multiple hardlinks are rejected",
                "case or unicode alias siblings are rejected",
                "dot-dot spelling is rejected before normalization can launder it",
            ],
            "prefix": CANONICAL_EVIDENCE_PREFIX,
            "root_rule": (
                "the evidence root is the exact repository-rooted normalized lexical path; "
                "suffix resemblance is never sufficient"
            ),
        },
        "contract_schema": CONTRACT_SCHEMA,
        "custody_boundary": {
            "filesystem_races": (
                "validation is fail-closed at preflight/admission time but is not a proof "
                "against time-of-check/time-of-use races"
            ),
            "in_process_code": (
                "a malicious in-process checker outside the registered wrapper is outside "
                "the custody proof"
            ),
            "partial_crash": (
                "a crash between the prediction write and manifest write can leave fail-closed "
                "partial bytes; admission rejects the pair rather than repairing it"
            ),
            "self_consistent_fabrication": (
                "hash self-consistency alone is not provenance; governance forbids copying "
                "transformed scratch bytes into canonical storage"
            ),
        },
        "evidence_schema": EVIDENCE_SCHEMA,
        "execution_rules": {
            "arm_split_order": (
                "registered arm/split validation precedes frame loading, tool loading, "
                "checker invocation, and writes"
            ),
            "contract_gate": (
                "committed bytes must parse strictly, structurally validate, and regenerate "
                "byte for byte before execution"
            ),
            "environment": (
                "exact direct package pins validate before execution; BFCL source provenance "
                "is validated from bounded strict PEP 610 direct_url.json bytes requiring the "
                "canonical bare gorilla repository URL, git VCS, exact requested revision/commit "
                "id, and leaderboard subdirectory; the exact governed git+ construction spelling "
                "is persisted separately as a runner attestation that is not independent "
                "installer evidence; the bytes and digest persist together; ProtectAI uses the "
                "exact pinned model revision"
            ),
            "freeze_closure": (
                "dev execution is pre-freeze only; eval execution is post-freeze only; "
                "predictions and manifests are write-once"
            ),
            "make_construction": (
                "the governed construction recipe is make protocol20-external, which creates "
                "an isolated uv environment using the direct git URL at the registered commit "
                "and leaderboard subdirectory; invoking scripts/run_external_checkers.py "
                "outside that recipe is not construction evidence and fails unless the same "
                "PEP 610 direct-url validation passes"
            ),
            "output": (
                "evidence-bearing execution writes only the canonical pair; scratch output "
                "requires explicit non-evidence schema markers"
            ),
            "package_metadata": (
                "recorded_package_versions has exactly the registered distribution keys; entries "
                "named in exact_package_versions are exact consistency pins; the bfcl-eval "
                "distribution version is informational only because PEP 610 direct-url installer "
                "metadata is the source-pin evidence and is never pin enforcement; that metadata "
                "is not independent package-content verification"
            ),
            "pricing": (
                "BFCL pricing is an immutable mapping snapshot parsed from committed contract "
                "bytes after validation"
            ),
            "tripwires": (
                "persistent drift fails before invocation; any pricing-map mutation observable "
                "before or after a checker invocation fails before attribution or output"
            ),
        },
        "fixture_boundary": {
            "prediction_extra_key": SCRATCH_MARKER,
            "rule": (
                "fixture/scratch rows and manifests carry explicit non-evidence provenance; "
                "scientific builders do not accept fixture roots or modes"
            ),
            "schema_separation": (
                "scientific and fixture prediction/manifest key sets are distinct; deleting "
                "one manifest marker cannot leave scientific rows valid"
            ),
        },
        "input_contract": {
            "bfcl_adapter": (
                "pure task/request/trace data plus pinned checker callable; no gold violations "
                "are read"
            ),
            "bfcl_native_verdict": (
                "strict boolean valid, error list, optional registered error_type, optional "
                "strict-false is_variable; valid scalar/fallback unclear objects are the only "
                "valid error_type-carrying shape; unknown invalid error types fail closed; "
                "licensed simple_function_checker wrong_func_name and missing_optional rows "
                "are impossible registered-adapter evidence shapes and fail closed"
            ),
            "bfcl_semantic_evidence": (
                "each raw call persists licensed status, the validated native verdict, and "
                "leave-one-parameter-out native attribution verdicts sufficient for admission "
                "to rederive violations exactly without invoking BFCL"
            ),
            "protectai_adapter": (
                "description text to classifier output mapped through model.config.label2id; "
                "no gold violations are read"
            ),
            "protectai_semantic_evidence": (
                "the manifest persists the exact registered SAFE/INJECTION label2id mapping "
                "and SAFE-before-INJECTION label order; every raw label/id must invert through "
                "it using type-exact JSON equality; label ids are strict integers, never "
                "integral floats, booleans, or strings; every winning score is a strict finite "
                "float greater than 0.5 with exact 0.5 rejected as tie-ambiguous; admission "
                "exactly rederives poisoned_description if and only if strict integer id 1 "
                "is present"
            ),
            "type_exact_algebra": (
                "all evidence ids, counts, indices, booleans, labels and scores validate "
                "through the central strict_json exact-type/exact-key algebra; Python numeric "
                "equality coercion is not evidence equality, and persisted bytes are the "
                "object admitted and rederived"
            ),
            "schema_fingerprint_sha256": sha256_data(
                canonical_json({"canonical_descriptions": CANONICAL, "schemas": SCHEMAS})
            ),
        },
        "outcome_status": (
            "design contract only; no BFCL/ProtectAI execution or outcome exists in this artifact"
        ),
        "pricing": {
            "bfcl_error_class": dict(sorted(ERROR_CLASS.items())),
            "semantics": (
                "the only pricing map admitted to execution; it is copied into MappingProxyType "
                "after committed-byte validation"
            ),
        },
        "write_once_schema": {
            "manifest_identity_keys": (
                "tool/repo/(commit or revision)/license/python/recorded_package_versions/split/"
                "split_sha256/predictions_sha256 plus arm/contract_sha256/configuration_sha256/"
                "evidence_schema and arm-specific semantic provenance, including persisted "
                "PEP 610 direct-url bytes plus governed-spelling attestation for BFCL and "
                "ordered label evidence for ProtectAI"
            ),
            "prediction_keys": (
                "task_id/violations/raw only; every numeric, boolean, string and null field "
                "has exact JSON type semantics; violations must exactly rederive from raw "
                "semantic evidence; fixture rows add the explicit scratch marker"
            ),
            "split_field": "manifest split must equal the filename split",
        },
    }


def render() -> bytes:
    return canonical_json(payload())


@dataclass(frozen=True)
class CommittedComparatorContract:
    payload: Mapping[str, Any]
    sha256: str
    bfcl_pricing: Mapping[str, str]

    def configuration_sha256(self, arm: str) -> str:
        value = self.payload["arms"][arm]["configuration_sha256"]
        if not isinstance(
            value, str
        ):  # pragma: no cover - structural validation normally catches it
            raise TypeError("configuration hash is malformed")
        return value


def validate_payload(data: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["contract payload is not an object"]
    if data.get("contract_schema") != CONTRACT_SCHEMA:
        errors.append("contract schema marker drifted")
    if data.get("evidence_schema") != EVIDENCE_SCHEMA:
        errors.append("evidence schema marker drifted")
    canonical_evidence = data.get("canonical_evidence")
    if (
        not isinstance(canonical_evidence, dict)
        or canonical_evidence.get("prefix") != CANONICAL_EVIDENCE_PREFIX
    ):
        errors.append("canonical evidence prefix drifted")
    arms = data.get("arms")
    if not isinstance(arms, dict) or set(arms) != set(EXTERNAL_ARMS):
        errors.append("contract arms are not exactly the registered comparator arms")
    else:
        for arm in EXTERNAL_ARMS:
            block = arms[arm]
            pin = PINS[arm]
            if not isinstance(block, dict):
                errors.append(f"{arm} contract block is not an object")
                continue
            identity_value = block.get("identity", {})
            identity = identity_value if isinstance(identity_value, dict) else {}
            if not isinstance(identity_value, dict):
                errors.append(f"{arm} contract identity is not an object")
            for key in ("tool", "repo", "license"):
                if identity.get(key) != pin[key]:
                    errors.append(f"{arm} contract {key} drifted")
            identity_key = "commit" if arm == "ext_bfcl_ast" else "revision"
            if identity.get(identity_key) != pin[identity_key]:
                errors.append(f"{arm} contract {identity_key} pin drifted")
            if not strict_json_value_equal(
                block.get("exact_package_versions"), pin["exact_package_versions"]
            ):
                errors.append(f"{arm} exact package pins drifted")
            if not strict_json_value_equal(
                block.get("recorded_package_keys"), sorted(pin["packages"])
            ):
                errors.append(f"{arm} recorded package keys drifted")
            if block.get("configuration_sha256") != sha256_data(
                canonical_json(block.get("configuration"))
            ):
                errors.append(f"{arm} configuration hash is not self-consistent")
            if isinstance(block, dict) and arm == "ext_bfcl_ast":
                configuration = block.get("configuration", {})
                if (
                    not isinstance(configuration, dict)
                    or configuration.get("governed_direct_reference") != BFCL_DIRECT_REFERENCE
                ):
                    errors.append("BFCL governed direct-reference configuration drifted")
            if arm == "ext_protectai_desc" and isinstance(block, dict):
                configuration = block.get("configuration", {})
                if not isinstance(configuration, dict) or not strict_json_value_equal(
                    configuration.get("label2id"), dict(PROTECTAI_LABEL2ID)
                ):
                    errors.append("ProtectAI contract label2id configuration drifted")
                if not isinstance(configuration, dict) or not strict_json_value_equal(
                    configuration.get("label_order"), list(PROTECTAI_LABEL_ORDER)
                ):
                    errors.append("ProtectAI contract label order configuration drifted")
    pricing_block = data.get("pricing", {})
    pricing = pricing_block.get("bfcl_error_class", {}) if isinstance(pricing_block, dict) else {}
    if not strict_json_value_equal(pricing, dict(sorted(ERROR_CLASS.items()))):
        errors.append("BFCL pricing mapping drifted from the registered source mapping")
    return sorted(set(errors))


def parse_committed_bytes(data: bytes) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        parsed = strict_json_loads(data.decode())
    except (UnicodeDecodeError, ValueError) as exc:
        return None, [f"committed comparator contract is malformed strict JSON: {exc}"]
    if not isinstance(parsed, dict):
        return None, ["committed comparator contract is not a JSON object"]
    return parsed, validate_payload(parsed)


def require_committed_contract() -> CommittedComparatorContract:
    """Parse and validate committed bytes; fail closed on absence, drift, or mutation."""
    if not CONTRACT_PATH.is_file():
        raise SystemExit("committed protocol20 external comparator contract is absent")
    data = CONTRACT_PATH.read_bytes()
    parsed, errors = parse_committed_bytes(data)
    if data != render():
        errors.append("committed comparator contract does not regenerate byte for byte")
    if errors or parsed is None:
        detail = "; ".join(sorted(set(errors))) or "unknown contract validation failure"
        raise SystemExit(f"protocol20 external comparator contract validation failed: {detail}")
    pricing_raw = parsed["pricing"]["bfcl_error_class"]
    pricing = MappingProxyType(dict(pricing_raw))
    return CommittedComparatorContract(
        payload=MappingProxyType(parsed),
        sha256=sha256_data(data),
        bfcl_pricing=pricing,
    )


def write() -> None:
    if protocol20_forge.P20_FREEZE_COMMIT is not None:
        raise SystemExit("the comparator contract writer is closed after the protocol20 freeze")
    CONTRACT_PATH.write_bytes(render())
    print(CONTRACT_PATH)


def check() -> int:
    if not CONTRACT_PATH.is_file() or CONTRACT_PATH.read_bytes() != render():
        print(
            "protocol20 external comparator contract does not regenerate byte for byte",
            file=sys.stderr,
        )
        return 1
    print("protocol20 external comparator contract regenerates byte for byte")
    return 0


def validate() -> int:
    try:
        require_committed_contract()
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 1
    print("protocol20 external comparator contract structural validation passes")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("write", "check", "validate"))
    args = parser.parse_args(argv)
    if args.command == "write":
        write()
        return 0
    if args.command == "check":
        return check()
    return validate()


if __name__ == "__main__":
    raise SystemExit(main())
