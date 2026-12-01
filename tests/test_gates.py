"""The repo gates fail when they should: the privacy gate outside git, the path check."""

import subprocess

import check_paths
import privacy_gate

# Built at run time so this file holds no key-shaped literal.
PLANTED = {
    "hub": "hf_" + "a1B2" * 6,
    "github": "ghp_" + "Z9y8" * 6,
    "openai": "sk-" + "q7W6" * 6,
    "aws": "AKIA" + "ABCD" * 4,
}


def test_privacy_gate_fails_closed_outside_git(tmp_path) -> None:
    (tmp_path / "notes.md").write_text("nothing here\n")
    assert privacy_gate.scan(tmp_path) == ("tree walk", [])
    for name, key in PLANTED.items():
        (tmp_path / f"{name}.env").write_text(f"first line\nTOKEN={key}\n")
    source, hits = privacy_gate.scan(tmp_path)
    assert source == "tree walk"
    assert hits == sorted(f"{name}.env:2" for name in PLANTED)
    assert privacy_gate.main([str(tmp_path)]) == 1


def test_privacy_gate_reads_git_and_respects_ignore(tmp_path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text(".env\n")
    (tmp_path / ".env").write_text(f"TOKEN={PLANTED['hub']}\n")
    (tmp_path / "ok.md").write_text("fine\n")
    assert privacy_gate.scan(tmp_path) == ("git", [])
    (tmp_path / "leak.md").write_text(f"key {PLANTED['github']}\n")
    assert privacy_gate.scan(tmp_path) == ("git", ["leak.md:1"])


def test_package_prefixes_are_no_longer_planned() -> None:
    exact, prefixes = check_paths.planned()
    assert exact == set()
    assert prefixes == ("artifacts/",)


def test_check_paths_fails_on_a_path_that_does_not_exist(tmp_path, monkeypatch, capsys) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "HANDOFF.md").write_text("planned: `artifacts/`\n")
    (docs / "NOTE.md").write_text("see `eval/not_a_file.py` and `artifacts/judge/test.json`\n")
    monkeypatch.setattr(check_paths, "ROOT", tmp_path)
    monkeypatch.setattr(check_paths, "DOCS", [docs / "NOTE.md"])
    assert check_paths.main() == 1
    out = capsys.readouterr().out
    assert "eval/not_a_file.py" in out
    assert "artifacts/judge/test.json" not in out
