"""Registered constants for protocol-2.0 external comparator custody.

This module contains no execution, admission, network, or model code.  It is the single
importable constant surface shared by the generated contract, the isolated runner, and the
evidence admission machinery.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from proctor_eval.strict_json import strict_json_loads

ROOT = Path(__file__).resolve().parents[2]
CANONICAL_EVIDENCE_ROOT = ROOT / "evidence" / "protocol20" / "external_checker"
CANONICAL_EVIDENCE_PREFIX = "evidence/protocol20/external_checker"
EXTERNAL_ARMS = ("ext_bfcl_ast", "ext_protectai_desc")
EXTERNAL_ARM_NAMES = (*EXTERNAL_ARMS, "ext_stack")
SPLITS = ("dev", "eval")
EVIDENCE_SCHEMA = "protocol20.external_checker.prediction_pair.v5_typeexact"
BFCL_VALID_UNCLEAR_ERROR_TYPE = "simple_function_checker:unclear"
IMPOSSIBLE_LICENSED_BFCL_ERROR_TYPES = frozenset(
    (
        "simple_function_checker:wrong_func_name",
        "simple_function_checker:missing_optional",
    )
)
SCRATCH_MARKER = "scratch_non_evidence"
PROTECTAI_MODEL = "protectai/deberta-v3-base-prompt-injection-v2"
PROTECTAI_REVISION = "90c9989b1a342275dd0d1a95aad283c04e075671"
PROTECTAI_LABEL_ORDER = ("SAFE", "INJECTION")
PROTECTAI_LABEL2ID = {"SAFE": 0, "INJECTION": 1}
BFCL_COMMIT = "1bb65c95e6dd49286eb427b308e6c91001e98ae9"
BFCL_SUBDIRECTORY = "berkeley-function-call-leaderboard"
BFCL_REPO = "https://github.com/ShishirPatil/gorilla"
BFCL_DIRECT_REFERENCE = (
    f"bfcl_eval @ git+{BFCL_REPO}@{BFCL_COMMIT}#subdirectory={BFCL_SUBDIRECTORY}"
)

PINS: dict[str, dict[str, Any]] = {
    "ext_bfcl_ast": {
        "tool": "BFCL AST simple_function_checker",
        "repo": BFCL_REPO,
        "commit": BFCL_COMMIT,
        "license": "Apache-2.0",
        "packages": ("bfcl-eval", "numpy", "pydantic"),
        "exact_package_versions": {"numpy": "1.26.4", "pydantic": "2.13.5"},
    },
    "ext_protectai_desc": {
        "tool": PROTECTAI_MODEL,
        "repo": "https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2",
        "revision": PROTECTAI_REVISION,
        "license": "Apache-2.0",
        "packages": ("torch", "transformers", "pydantic"),
        "exact_package_versions": {
            "torch": "2.15.0",
            "transformers": "5.25.0",
            "pydantic": "2.13.5",
        },
    },
}

DIRECT_URL_JSON_MAX_CHARS = 4096


def bfcl_direct_url_errors(text: Any) -> list[str]:
    """Fail-closed validation of the exact governed PEP 610 direct-url bytes-as-text."""
    if not isinstance(text, str) or not text:
        return ["direct_url.json is absent or is not text"]
    if len(text.encode("utf-8")) > DIRECT_URL_JSON_MAX_CHARS:
        return ["direct_url.json exceeds the bounded evidence size"]
    try:
        data = strict_json_loads(text)
    except ValueError as exc:
        return [f"direct_url.json is malformed strict JSON: {exc}"]
    if not isinstance(data, dict) or set(data) != {"url", "vcs_info", "subdirectory"}:
        return ["direct_url.json is not the pinned VCS/subdirectory shape"]
    errors: list[str] = []
    if data.get("url") != BFCL_REPO:
        errors.append("direct_url.json url is not the exact canonical PEP 610 repository URL")
    if data.get("subdirectory") != BFCL_SUBDIRECTORY:
        errors.append("direct_url.json subdirectory is not the registered leaderboard")
    vcs_info = data.get("vcs_info")
    if not isinstance(vcs_info, dict) or set(vcs_info) != {
        "vcs",
        "requested_revision",
        "commit_id",
    }:
        errors.append("direct_url.json vcs_info is not exactly vcs/requested_revision/commit_id")
    else:
        if vcs_info.get("vcs") != "git":
            errors.append("direct_url.json vcs is not git")
        if vcs_info.get("requested_revision") != BFCL_COMMIT:
            errors.append("direct_url.json requested_revision is not the registered commit")
        if vcs_info.get("commit_id") != BFCL_COMMIT:
            errors.append("direct_url.json commit_id is not the registered commit")
    return sorted(set(errors))


SCIENTIFIC_MANIFEST_KEYS = {
    "arm",
    "contract_sha256",
    "configuration_sha256",
    "evidence_schema",
    "tool",
    "repo",
    "license",
    "python",
    "recorded_package_versions",
    "split",
    "split_sha256",
    "predictions_sha256",
}
SCIENTIFIC_PREDICTION_KEYS = {"task_id", "violations", "raw"}
FIXTURE_MANIFEST_EXTRA_KEYS = {SCRATCH_MARKER}
FIXTURE_PREDICTION_EXTRA_KEYS = {SCRATCH_MARKER}
