"""The declared packaging is the import surface: every package the Makefile puts on
PYTHONPATH is installed by `uv sync`, imports and `python -m` resolve without PYTHONPATH,
and the editable install resolves inside the tree so ROOT-derived artifact paths hold.

The static pyproject checks are what guards `uv build`: setuptools auto-discovery, which
fails on this multi-root flat layout with "multiple top-level packages", only runs when no
explicit `packages` list exists, so the explicit list and a matching tree are the regression.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())

PACKAGES = [
    "proctor_schema",
    "proctor_forge",
    "proctor_oracle",
    "proctor_eval",
    "proctor_model",
    "proctor_judge",
    "proctor_schema_check",
]

# Where each package lives in the multi-root layout, owner directory first.
PACKAGE_DIRS = {
    "proctor_schema": "schema/proctor_schema",
    "proctor_forge": "forge/proctor_forge",
    "proctor_oracle": "oracle/proctor_oracle",
    "proctor_eval": "eval/proctor_eval",
    "proctor_model": "model/proctor_model",
    "proctor_judge": "baselines/judge/proctor_judge",
    "proctor_schema_check": "baselines/schema_check/proctor_schema_check",
}


def clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def run_clean(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        cwd=cwd,
        env=clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_build_system_is_setuptools_not_legacy_fallback() -> None:
    build = PYPROJECT["build-system"]
    assert build["build-backend"] == "setuptools.build_meta"
    assert any(requirement.startswith("setuptools") for requirement in build["requires"])


def test_packages_are_declared_explicitly_and_match_the_tree() -> None:
    setuptools = PYPROJECT["tool"]["setuptools"]
    assert sorted(setuptools["packages"]) == sorted(PACKAGES)
    package_dir = setuptools["package-dir"]
    for name, relative in PACKAGE_DIRS.items():
        assert package_dir[name] == relative
        package_path = ROOT / relative
        assert package_path.is_dir(), f"{relative} missing"
        assert (package_path / "__init__.py").is_file(), f"{relative} is not a package"


def test_every_proctor_package_in_the_tree_is_declared() -> None:
    # A new proctor_* package that is not in the explicit list would build an incomplete
    # distribution: the declared set must cover every package directory in the tree.
    found = set()
    for owner in ("schema", "forge", "oracle", "eval", "model", "baselines"):
        owner_path = ROOT / owner
        if not owner_path.is_dir():
            continue
        for candidate in owner_path.rglob("proctor_*"):
            if (candidate / "__init__.py").is_file():
                found.add(candidate.name)
    assert found == set(PACKAGES)


def test_project_is_a_uv_package_not_virtual() -> None:
    # `package = false` made `uv sync` skip the project, which is why direct
    # `uv run python -m proctor_eval.cli` failed outside `make`.
    assert PYPROJECT.get("tool", {}).get("uv", {}).get("package", True) is not False


def test_packages_import_without_pythonpath_outside_the_tree(tmp_path: Path) -> None:
    names = ", ".join(PACKAGES)
    result = run_clean([sys.executable, "-c", f"import {names}"], cwd=tmp_path)
    assert result.returncode == 0, result.stderr


def test_module_execution_without_pythonpath_outside_the_tree(tmp_path: Path) -> None:
    # No argument exits 1 with a usage line; the regression is ModuleNotFoundError.
    result = run_clean([sys.executable, "-m", "proctor_eval.cli"], cwd=tmp_path)
    assert "ModuleNotFoundError" not in result.stderr
    assert "usage" in result.stderr.lower()


def test_editable_resolution_is_inside_the_tree(tmp_path: Path) -> None:
    # eval/proctor_eval/score.py derives ROOT as parents[2]; that only names the repository
    # when the import resolves inside the tree, so the card and artifact paths must too.
    result = run_clean(
        [sys.executable, "-c", "import proctor_eval.score as s; print(s.ROOT)"],
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == ROOT
