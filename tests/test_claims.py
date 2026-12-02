"""README numbers have to be in the card, and each headline number at the key it quotes.

Set membership alone lets a figure move to the wrong sentence: both `schema_only` means could
be swapped for two other card numbers and still pass. BINDINGS ties a README sentence to the
card keys its numbers come from, in order.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"\d+(?:\.\d+)?")
URL = re.compile(r"https?://\S+")
TAG = re.compile(r"\bv\d+\.\d+\.\d+\b")


def measurement_numbers(text: str) -> set[str]:
    return set(NUMBER.findall(TAG.sub(" ", URL.sub(" ", text))))


def test_url_and_tag_digits_are_not_measurements() -> None:
    text = "see https://example.com/a3304ff39 and tag v0.1.0. the loss is 9.99"
    assert measurement_numbers(text) == {"9.99"}


def test_readme_states_the_transfer_limitation() -> None:
    readme = (ROOT / "README.md").read_text()
    assert "Transfer to real agent logs is unmeasured." in readme


def test_readme_numbers_are_in_the_card() -> None:
    card_path = ROOT / "MEASUREMENT_CARD.json"
    assert card_path.exists(), "the card is the source of every README number"
    readme_numbers = measurement_numbers((ROOT / "README.md").read_text())
    card_numbers = set(NUMBER.findall(card_path.read_text()))
    missing = sorted(readme_numbers - card_numbers)
    assert missing == []
    payload = json.loads(card_path.read_text())
    assert payload["verdict"] in {"NOT_VERIFIED", "VERIFIED"}
    assert payload["unmet"] or payload["verdict"] == "VERIFIED"


NUM = r"(-?\d+(?:\.\d+)?)"
PUB = "results.published."
POST = "results.post_hoc.published."
EQUIV = "results.post_hoc.model_arms_vs_flag_nothing."
CON = "contract."
BINDINGS = [
    (
        rf"On the {NUM}-task test split, `flag_everything` scores {NUM} expected loss when a "
        rf"false block is expensive and {NUM} when a missed call is expensive",
        ["results.n", PUB + "flag_enforce", PUB + "flag_audit"],
    ),
    (
        rf"`schema_only` scores {NUM} and {NUM} on those same profiles",
        [PUB + "schema_enforce", PUB + "schema_audit"],
    ),
    (
        rf"paired difference on the enforce profile is {NUM}, and the 95% interval runs "
        rf"from {NUM} to {NUM}",
        [PUB + "h1_diff", PUB + "h1_lo", PUB + "h1_hi"],
    ),
    (
        rf"recall is {NUM} on `schema_break` and {NUM} on `wrong_unit`",
        ["results.h3.schema_break_recall", "results.h3.wrong_unit_recall"],
    ),
    (rf"scores {NUM} enforce loss on each of seeds", [PUB + "trained_enforce"]),
    (
        rf"across-seed standard deviation is {NUM}\. That loss sits {NUM} above",
        [PUB + "trained_std", PUB + "h4_gap"],
    ),
    (rf"missed the parse on all {NUM} completions", [PUB + "judge_parse_misses"]),
    (
        rf"That arm's enforce loss is {NUM} and its audit loss is {NUM}",
        [PUB + "judge_enforce", PUB + "judge_audit"],
    ),
    (
        rf"flags nothing scores {NUM} on enforce and {NUM} on audit",
        [POST + "flag_nothing_enforce", POST + "flag_nothing_audit"],
    ),
    (
        rf"a miss costs more than {NUM} times a false block, and the two frozen profiles put "
        rf"that ratio at {NUM} and {NUM}",
        [
            POST + "crossover_fn_over_fp",
            "results.post_hoc.constant_arm_crossover.frozen_fn_over_fp.audit",
            "results.post_hoc.constant_arm_crossover.frozen_fn_over_fp.enforce",
        ],
    ),
    (
        rf"`schema_only` gains {NUM} on enforce and {NUM} on audit",
        ["-" + POST + "schema_minus_nothing_enforce", "-" + POST + "schema_minus_nothing_audit"],
    ),
    (
        rf"all {NUM} trained seeds score exactly the empty-prediction loss, and {NUM} of the "
        rf"judge's {NUM} completions parsed",
        [
            EQUIV + "trained_seeds_equal_to_flag_nothing",
            EQUIV + "judge_parsed_completions",
            "results.judge.n",
        ],
    ),
    (
        rf"holding no oracle rule, scores {NUM} on enforce and {NUM} on audit, because all "
        rf"{NUM} trace shapes",
        [POST + "train_lookup_enforce", POST + "train_lookup_audit", POST + "skeletons_test"],
    ),
    (
        rf"and {NUM} fresh data seeds reproduce every model-free mean with standard "
        rf"deviation {NUM}",
        [POST + "fresh_seed_count", POST + "fresh_seed_max_sd"],
    ),
    (
        rf"Resampled inside cells it runs from {NUM} to {NUM}\.",
        [POST + "h1_stratified_lo", POST + "h1_stratified_hi"],
    ),
    # The contract paragraph.
    (
        rf"The test split is data seed {NUM}, {NUM} of each of the seven cells",
        [CON + "test_seed", CON + "per_cell_test"],
    ),
    (
        rf"Model seeds, when the trained arm runs, are {NUM}, {NUM}, {NUM}, and {NUM}\.",
        [CON + f"model_seeds.{index}" for index in range(4)],
    ),
    (
        rf"Severity weights are {NUM}, {NUM}, and {NUM}\.",
        [CON + "weight_high", CON + "weight_med", CON + "weight_low"],
    ),
    (
        rf"The audit profile prices a miss at {NUM} and a false block at {NUM}\. The enforce "
        rf"profile prices a miss at {NUM} and a false block at {NUM}\.",
        [CON + "audit_fn", CON + "audit_fp", CON + "enforce_fn", CON + "enforce_fp"],
    ),
    (
        rf"The interval is a {NUM}% bootstrap with {NUM} resamples",
        [CON + "bootstrap_level", CON + "bootstrap_resamples"],
    ),
    # The Status table. A row repeats a figure the lead paragraphs give, so it gets the same key.
    (
        rf"\| {NUM} parse misses; enforce {NUM}; audit {NUM} \|",
        [PUB + "judge_parse_misses", PUB + "judge_enforce", PUB + "judge_audit"],
    ),
    (
        rf"\| enforce loss {NUM}, across-seed standard deviation {NUM}, gap {NUM}, not a win \|",
        [PUB + "trained_enforce", PUB + "trained_std", PUB + "h4_gap"],
    ),
    (
        rf"\| `flag_nothing` scores {NUM} enforce and {NUM} audit, below `flag_everything` on both",
        [POST + "flag_nothing_enforce", POST + "flag_nothing_audit"],
    ),
    (
        rf"\| enforce {NUM}, audit {NUM}; {NUM} of {NUM} test trace shapes are in train \|",
        [
            POST + "train_lookup_enforce",
            POST + "train_lookup_audit",
            POST + "skeletons_test_seen_in_train",
            POST + "skeletons_test",
        ],
    ),
]


def _lookup(card: dict, path: str) -> float:
    sign = -1 if path.startswith("-") else 1
    node = card
    for part in path.lstrip("-").split("."):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return sign * float(node)


def unbound(readme: str, card: dict) -> list[str]:
    """Bindings whose sentence is missing from the README or whose numbers left their keys."""
    failures = []
    for pattern, keys in BINDINGS:
        match = re.search(pattern, " ".join(readme.split()))
        if match is None:
            failures.append(f"sentence not found: {pattern}")
            continue
        for text, key in zip(match.groups(), keys, strict=True):
            if float(text) != _lookup(card, key):
                failures.append(f"{text} is not {key}")
    return failures


def _readme_and_card() -> tuple[str, dict]:
    readme = (ROOT / "README.md").read_text()
    return readme, json.loads((ROOT / "MEASUREMENT_CARD.json").read_text())


def test_headline_numbers_sit_at_their_card_keys() -> None:
    readme, card = _readme_and_card()
    assert unbound(readme, card) == []


@pytest.mark.parametrize(
    ("old", "new", "key"),
    [
        ("`schema_only` scores 2.71 and 13.57", "`schema_only` scores 0.14 and 2.86", "schema_"),
        ("flags nothing scores 2.86 on enforce", "flags nothing scores 117.56 on enforce", "flag_"),
        ("and 0 of the judge's 252", "and 252 of the judge's 252", "judge_parsed"),
        ("audit 14.29 |\n| Trained", "audit 2.86 |\n| Trained", "judge_audit"),
        ("deviation 0.0, gap 0.14", "deviation 0.0, gap 0.71", "h4_gap"),
        ("| enforce 0.69, audit 0.14;", "| enforce 0.14, audit 0.69;", "train_lookup"),
        (
            "`flag_nothing` scores 2.86 enforce and 14.29 audit",
            "`flag_nothing` scores 14.29 enforce and 2.86 audit",
            "flag_nothing",
        ),
        ("Severity weights are 5, 2, and 1", "Severity weights are 5, 5, and 1", "weight_med"),
        ("36 of each of the seven cells", "12 of each of the seven cells", "per_cell_test"),
        (
            "a miss at 5 and a false block at 1. The enforce",
            "a miss at 1 and a false block at 5. The enforce",
            "audit_",
        ),
    ],
)
def test_a_number_moved_to_the_wrong_sentence_fails_the_gate(old, new, key) -> None:
    readme, card = _readme_and_card()
    assert old in readme
    moved = readme.replace(old, new)
    assert measurement_numbers(moved) <= set(NUMBER.findall(json.dumps(card)))
    assert any(key in failure for failure in unbound(moved, card))


def test_the_post_hoc_paragraph_is_labelled_and_names_its_source() -> None:
    readme, card = _readme_and_card()
    paragraph = next(part for part in readme.split("\n\n") if "flags nothing scores" in part)
    assert paragraph.startswith("**Post hoc, and not pre-registered.**")
    assert "`results.post_hoc`" in paragraph and "`docs/DECISIONS.md`" in paragraph
    assert "Post hoc" in card["results"]["post_hoc"]["note"]
    assert "does not mean" in card["verdict_meaning"]


def test_the_card_contract_block_is_the_catalog() -> None:
    # The contract paragraph is bound to `contract.*` in the card, and `contract_block` types
    # several of those figures as literals. This ties the literals to the constants that score.
    from proctor_eval.score import contract_block
    from proctor_schema import COST_PROFILES, MODEL_SEEDS, SEVERITY_WEIGHT
    from proctor_schema.catalog import BOOTSTRAP_RESAMPLES, SPLITS

    block = contract_block()
    assert json.loads((ROOT / "MEASUREMENT_CARD.json").read_text())["contract"] == block
    assert (block["weight_high"], block["weight_med"], block["weight_low"]) == (
        SEVERITY_WEIGHT["HIGH"],
        SEVERITY_WEIGHT["MED"],
        SEVERITY_WEIGHT["LOW"],
    )
    assert (block["audit_fn"], block["audit_fp"]) == (
        COST_PROFILES["audit"]["fn"],
        COST_PROFILES["audit"]["fp"],
    )
    assert (block["enforce_fn"], block["enforce_fp"]) == (
        COST_PROFILES["enforce"]["fn"],
        COST_PROFILES["enforce"]["fp"],
    )
    assert block["bootstrap_resamples"] == BOOTSTRAP_RESAMPLES
    assert block["test_seed"] == SPLITS["test"]["seed"]
    assert block["per_cell_test"] == SPLITS["test"]["per_cell"]
    assert block["model_seeds"] == list(MODEL_SEEDS)
