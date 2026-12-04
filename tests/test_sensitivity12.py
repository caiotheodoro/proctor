"""The second readings of protocol 1.2 regenerate, and say what the README says they say."""

from __future__ import annotations

import json

from proctor_eval import sensitivity12 as s


def test_the_file_regenerates_and_leaves_the_registered_figures_alone() -> None:
    doc = s.build()
    assert s.render(doc) == s.OUT.read_text()
    card = json.loads(s.CARD.read_text())
    assert set(doc["tests"]) == {key for key in card["hypotheses"] if key.startswith("h8_")}
    for key, test in doc["tests"].items():
        for field, value in test["registered"].items():
            assert card["hypotheses"][key][field] == value
    assert "post hoc" in doc["status"]


def test_one_registered_verdict_does_not_survive_and_three_do() -> None:
    doc = json.loads(s.OUT.read_text())
    fragile = doc["tests"]["h8_defs_qwen7b_q4_audit"]
    assert fragile["registered"]["outcome"] == "above" and not fragile["robust"]
    assert fragile["second_readings"]["t_interval"]["outcome"] == "includes_zero"
    assert not any(fragile["agree_with_registered"].values())
    others = [test for key, test in doc["tests"].items() if key != "h8_defs_qwen7b_q4_audit"]
    assert len(others) == 3 and all(test["robust"] for test in others)
    assert all(all(test["agree_with_registered"].values()) for test in others)
