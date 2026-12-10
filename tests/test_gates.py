"""The repo gates fail when they should: the privacy gate outside git, the path check."""

import subprocess

import check_paths
import privacy_gate
import pytest

# Built at run time so this file holds no key-shaped literal.
PLANTED = {
    "hub": "hf_" + "a1B2" * 6,
    "github": "ghp_" + "Z9y8" * 6,
    "github_fine_grained": "github_" + "pat_" + "11AB" * 5 + "_" + "c3D4" * 10,
    "openai": "sk-" + "q7W6" * 6,
    "openai_project": "sk-" + "proj-" + "aB3_" * 5 + "-" + "xY9z" * 8,
    "openai_service": "sk-" + "svcacct-" + "Mn4_" * 10,
    "anthropic": "sk-" + "ant-" + "api03-" + "Kp5-" * 6 + "_" + "rT2u" * 12,
    "aws": "AKIA" + "ABCD" * 4,
    "aws_session": "ASIA" + "WXYZ" * 4,
    "google": "AI" + "za" + "Sy" + "bC4_" * 8 + "-",
    "slack_bot": "xox" + "b-" + "1234567890" + "-" + "0987654321" + "-" + "aBcD" * 6,
    "slack_user": "xox" + "p-" + "1234567890" + "-" + "aBcD" * 6,
    "slack_app": "xap" + "p-" + "1-A0123-" + "4567890123" + "-" + "ef01" * 8,
    "stripe": "sk_" + "live_" + "4eC3" * 6,
    "gitlab": "glp" + "at-" + "h8J_" * 5,
    "bearer": "Bearer " + "eyJh" * 6,
    "modal_token_id": "ak-" + "A0b1C2d3E4f5G6h7I8j9K0",
    "modal_token_secret": "as-" + "Z9y8X7w6V5u4T3s2R1q0P9",
    "pem": "-----BEGIN " + "RSA PRIVATE " + "KEY-----",
}
# Shapes that are not keys and share a prefix with one. The gate has to stay quiet on these,
# or it would be switched off the first time a slug tripped it.
BENIGN = [
    "task-00012-wrong_tool-transfer-dev-split",
    "risk-adjusted-expected-loss-profile",
    "desk-" + "a1b2" * 8,
    "sk-short",
    "ak-short",
    "as-short",
    "ak-" + "0123456789abcdefghijk",  # one short of the Modal token-id shape
    "as-" + "mnopqrstuvwxyz01234567x",  # one past the Modal token-secret shape
    "oak-0123456789abcdefghijkl",
    "sk_" + "test_fixture",
    "hf_hub",
    "ghp_x",
    "MOSAIKIA" + "ABCD" * 4,
    "xAIza" + "bC4_" * 9,
    "boxox" + "b-1234567890-abcdefghij",
    "6a1394eef492cfadb44b61916628fbe12ea634690047ce406343d1367b1e8f19",
    "-----BEGIN PUBLIC KEY-----",
    "-----BEGIN CERTIFICATE-----",
]


@pytest.mark.parametrize("name", sorted(PLANTED))
def test_privacy_gate_knows_the_shape(name) -> None:
    line = f"TOKEN={PLANTED[name]}\n".encode()
    assert privacy_gate.KEY.search(line), name
    quoted = f'"api_key": "{PLANTED[name]}",\n'.encode()
    assert privacy_gate.KEY.search(quoted), name


@pytest.mark.parametrize("text", BENIGN)
def test_privacy_gate_stays_quiet_on_a_lookalike(text) -> None:
    assert not privacy_gate.KEY.search(f"value: {text}\n".encode()), text


def test_privacy_gate_is_clean_on_this_tree() -> None:
    source, hits = privacy_gate.scan(privacy_gate.ROOT)
    assert hits == [], (source, hits)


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


def test_check_paths_recognizes_packaging_directories() -> None:
    assert check_paths.is_repo_path("cli/proctor_cli/main.py")
    assert check_paths.is_repo_path("examples/providers/no_findings.py")


def test_package_prefixes_are_no_longer_planned() -> None:
    exact, prefixes = check_paths.planned()
    assert exact == {
        "PROTOCOL20_CARD.json",
        "docs/PRE-REGISTRATION-1.7.md",
        "docs/PRE-REGISTRATION-2.0.md",
        "evidence/external14/audit/human_labels.jsonl",
        "evidence/external15/audit/labels.jsonl",
    }
    assert prefixes == ("artifacts/", "evidence/protocol20/")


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
