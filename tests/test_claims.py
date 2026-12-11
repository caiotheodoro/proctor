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
from claims_numbers import NUMBER, measurement_numbers, measurement_spans
from hf_cards import README_SERIALIZATION_CAVEAT, SERIALIZATION_CAVEAT

ROOT = Path(__file__).resolve().parents[1]


def sig3(value: float) -> str:
    """Three-significant-digit rendering without exponent notation; integers stay exact."""
    number = float(value)
    if number.is_integer():
        return str(int(number))
    text = f"{number:.3g}"
    if "e" in text.lower():
        from decimal import Decimal

        text = format(Decimal(text), "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
    return text


def number_matches(text: str, value: float) -> bool:
    """A detail figure may be exact or rounded to the protocol-document three-digit form."""
    expected = float(value)
    return float(text) == expected or text == sig3(expected)


def numeric_renderings(payload: dict) -> set[str]:
    """Exact card digits plus the rounded renderings protocol details are allowed to carry."""
    raw = set(NUMBER.findall(json.dumps(payload)))
    found = set(raw)

    def walk(node) -> None:
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            found.add(str(node))
            rendered = sig3(float(node))
            found.add(rendered)
            found.add(rendered.lstrip("-"))

    walk(payload)
    return found


def detail_lines(*prefixes: str) -> list[str]:
    path = ROOT / "docs" / "PROTOCOLS.md"
    if not path.exists():
        return []
    return [line for line in path.read_text().splitlines() if line.startswith(prefixes)]


def split_protocols_doc(text: str, protocol: str) -> str:
    """The detail paragraph or paragraphs for one migrated protocol."""
    leads = {
        "1.1": ("**Protocol 1.1 detail.**",),
        "1.2": ("**Protocol 1.2 detail.**",),
        "1.3": ("**Protocol 1.3 detail.**",),
        "1.4": ("**Protocol 1.4 detail.**",),
        "1.5": ("**Protocol 1.5 detail.**",),
        "1.6": ("**Protocol 1.6 detail.**",),
    }
    if protocol not in leads:
        raise KeyError(protocol)
    return "\n".join(line for line in text.splitlines() if line.startswith(leads[protocol]))


def readme_and_detail(
    readme: str, readme_prefixes: tuple[str, ...], detail_prefixes: tuple[str, ...]
) -> str:
    lines = [line for line in readme.splitlines() if line.startswith(readme_prefixes)]
    lines += detail_lines(*detail_prefixes)
    return "\n".join(lines)


def test_url_and_tag_digits_are_not_measurements() -> None:
    text = "see https://example.com/a3304ff39 and tag v0.1.0. the loss is 9.99"
    assert measurement_numbers(text) == {"9.99"}


def test_measurement_spans_extract_identifier_digits_and_real_negative_signs() -> None:
    text = "H4 seed-11 Qwen2.5-1.5B loss [-114.85, -110.26] on 2026-12-09"
    assert [token for _, _, token in measurement_spans(text)] == [
        "4",
        "11",
        "2.5",
        "1.5",
        "-114.85",
        "-110.26",
    ]


def test_readme_states_the_transfer_limitation() -> None:
    readme = (ROOT / "README.md").read_text()
    assert "Transfer to real agent logs is unmeasured." in readme


STRESS_LEAD = "**Protocol 1.1, post hoc with respect to 1.0.**"
STRESS_ROW = "| Protocol 1.1"
STRESS12_LEAD = "**Protocol 1.2, post hoc with respect to 1.0 and 1.1.**"
STRESS12_ROW = "| Protocol 1.2"
SENS12_LEAD = "**Second readings of protocol 1.2, post hoc.**"
SENS12_ROW = "| Second readings of protocol 1.2"
EXT13_LEAD = "**Protocol 1.3, post hoc with respect to 1.0, 1.1 and 1.2.**"
EXT13_ROW = "| Protocol 1.3, post hoc to 1.0, 1.1 and 1.2"
EXT14_LEAD = "**Protocol 1.4, post hoc with respect to 1.0, 1.1, 1.2 and 1.3.**"
EXT14_ROW = "| Protocol 1.4, post hoc to 1.0, 1.1, 1.2 and 1.3"
EXT15_LEAD = (
    "**Protocol 1.5, post hoc with respect to 1.0, 1.1, 1.2, 1.3 and 1.4, "
    "and descriptive only after corrective demotion.**"
)
EXT15_ROW = "| Protocol 1.5, post hoc to 1.0, 1.1, 1.2, 1.3 and 1.4"
EXT16_LEAD = (
    "**Protocol 1.6, post hoc with respect to 1.0, 1.1, 1.2, 1.3, 1.4 and 1.5, "
    "and read-only after post-hoc corrective review.**"
)
EXT16_ROW = "| Protocol 1.6, post hoc to 1.0, 1.1, 1.2, 1.3, 1.4 and 1.5"
STAKES_LEAD = "**Stakes.**"
LATER_LEADS = (
    SENS12_LEAD,
    SENS12_ROW,
    EXT13_LEAD,
    EXT13_ROW,
    EXT14_LEAD,
    EXT14_ROW,
    EXT15_LEAD,
    EXT15_ROW,
    EXT16_LEAD,
    EXT16_ROW,
)


def split_readme(readme: str) -> tuple[str, str]:
    """The README minus its protocol 1.1 passages, and those passages.

    Each half is gated against its own card, so a 1.1 figure cannot vouch for a 1.0 sentence.
    Detail paragraphs live in `docs/PROTOCOLS.md`; only the matching detail prefix joins here.
    """
    stress = readme_and_detail(readme, (STRESS_LEAD, STRESS_ROW), ("**Protocol 1.1 detail.**",))
    stakes = [line for line in readme.splitlines() if line.startswith(STAKES_LEAD)]
    protocol_passages = {
        line
        for passages in (
            stress,
            split_readme_12(readme),
            split_readme_sens12(readme),
            split_readme_13(readme),
            split_readme_14(readme),
            split_readme_15(readme),
            split_readme_16(readme),
        )
        for line in passages.splitlines()
    }
    rest = [
        line for line in readme.splitlines() if line not in protocol_passages and line not in stakes
    ]
    return "\n".join(rest), stress


def split_readme_12(readme: str) -> str:
    """The protocol 1.2 passages. They are gated against `STRESS12_CARD.json` and nothing else."""
    return readme_and_detail(readme, (STRESS12_LEAD, STRESS12_ROW), ("**Protocol 1.2 detail.**",))


def test_trained_arm_figures_carry_the_serialization_caveat() -> None:
    trained_patterns = [pattern for pattern, keys in BINDINGS if PUB + "trained_enforce" in keys]
    assert trained_patterns, "the trained-arm binding itself is missing"
    caveats = (SERIALIZATION_CAVEAT, README_SERIALIZATION_CAVEAT)
    for line in (ROOT / "README.md").read_text().splitlines():
        flat = " ".join(line.split())
        if any(re.search(pattern, flat) for pattern in trained_patterns):
            assert any(caveat in line for caveat in caveats), line


def test_stakes_sentence_is_bound_to_costs_json() -> None:
    readme = (ROOT / "README.md").read_text()
    line = next(line for line in readme.splitlines() if line.startswith(STAKES_LEAD))
    costs = json.loads((ROOT / "evidence" / "costs.json").read_text())
    inputs = json.loads((ROOT / "evidence" / "cost_inputs.json").read_text())
    dollars = re.findall(r"(?<!\w)(\d+\.\d{2}) dollars", line)
    assert dollars == [
        f"{costs['readme']['miss_amount_mismatch_usd']:.2f}",
        f"{costs['readme']['false_block_usd']:.2f}",
    ]
    assert "at an assumed 5 minutes" in line
    assert inputs["review_minutes"]["central"] == 5


def test_readme_names_the_user() -> None:
    assert "operator of an agent gateway" in (ROOT / "README.md").read_text()


def test_readme_numbers_are_in_the_card() -> None:
    card_path = ROOT / "MEASUREMENT_CARD.json"
    assert card_path.exists(), "the card is the source of every README number"
    readme_numbers = measurement_numbers(split_readme((ROOT / "README.md").read_text())[0])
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
        (
            rf"\| enforce loss {NUM}, across-seed standard deviation {NUM}, gap {NUM}, "
            rf"not a win[^|]*\|"
        ),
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
    parts = path.lstrip("-").split(".")
    index = 0
    while index < len(parts):
        part = parts[index]
        if isinstance(node, list):
            node = node[int(part)]
            index += 1
        elif part in node:
            node = node[part]
            index += 1
        elif index + 1 < len(parts) and f"{part}.{parts[index + 1]}" in node:
            # Protocol 1.5 cost-ratio keys themselves contain one dot, as in ratio_0.2.
            node = node[f"{part}.{parts[index + 1]}"]
            index += 2
        else:
            node = node[part]
            index += 1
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
    readme = split_readme((ROOT / "README.md").read_text())[0]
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
    paragraphs = [
        part
        for part in readme.split("\n\n")
        if "flags nothing scores" in part or "lookup table fit on training labels" in part
    ]
    assert len(paragraphs) == 2
    assert all(part.startswith("**Post hoc, and not pre-registered.**") for part in paragraphs)
    combined = "\n\n".join(paragraphs)
    assert "`results.post_hoc`" in combined and "`docs/DECISIONS.md`" in combined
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


def test_sig3_avoids_exponents_and_keeps_integers_exact() -> None:
    assert sig3(1234.5) == "1230"
    assert sig3(176778.4) == "177000"
    assert sig3(1234) == "1234"
    assert sig3(0.086336) == "0.0863"


def test_no_readme_paragraph_runs_past_150_words() -> None:
    text = (ROOT / "README.md").read_text()
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    long = []
    for block in text.split("\n\n"):
        stripped = block.strip()
        if not stripped or stripped.startswith(("<", "#", "|")):
            continue
        if len(stripped.split()) > 150:
            long.append((len(stripped.split()), stripped[:80]))
    assert long == []


def test_readme_orders_plain_protocol_blocks_before_protocol10_history() -> None:
    readme = (ROOT / "README.md").read_text()
    stakes = readme.index(STAKES_LEAD)
    later = readme.index("## Later protocols")
    history = readme.index("## History: protocol 1.0")
    status = readme.index("## Status")
    figure = readme.index("docs/assets/fig-loss-light.svg")
    assert stakes < later < history < figure < status
    assert "## Results" not in readme


def test_later_readme_blocks_are_plain_and_short() -> None:
    leads = (
        STRESS_LEAD,
        STRESS12_LEAD,
        SENS12_LEAD,
        EXT13_LEAD,
        EXT14_LEAD,
        EXT15_LEAD,
        EXT16_LEAD,
    )
    lines = [
        line for line in (ROOT / "README.md").read_text().splitlines() if line.startswith(leads)
    ]
    assert len(lines) == len(leads)
    for line in lines:
        lead = next(item for item in leads if line.startswith(item))
        body = line[len(lead) :]
        assert "docs/PROTOCOLS.md#protocol-" in body
        assert "<details>" not in line and "<summary>" not in line
        sentences = [part for part in re.split(r"(?<=[.!?])\s+", body.strip()) if part]
        assert len(sentences) <= 5, (lead, sentences)
        # The fixed lead carries protocol numbers; the plain body carries at most two figures.
        assert len(measurement_numbers(body)) <= 2, (lead, measurement_numbers(body))


PROTOCOL_DOCS = {
    "1.1": ("STRESS_CARD.json", "**Protocol 1.1 detail.**"),
    "1.2": ("STRESS12_CARD.json", "**Protocol 1.2 detail.**"),
    "1.3": ("EXTERNAL13_CARD.json", "**Protocol 1.3 detail.**"),
    "1.4": ("EXTERNAL14_CARD.json", "**Protocol 1.4 detail.**"),
    "1.5": ("EXTERNAL15_CARD.json", "**Protocol 1.5 detail.**"),
}


def test_protocols_doc_numbers_are_in_their_cards() -> None:
    text = (ROOT / "docs" / "PROTOCOLS.md").read_text()
    for protocol, (card_name, lead) in PROTOCOL_DOCS.items():
        lines = split_protocols_doc(text, protocol).splitlines()
        lines = [line for line in lines if line.startswith(lead)]
        assert lines, protocol
        card = json.loads((ROOT / card_name).read_text())
        allowed = numeric_renderings(card)
        if protocol == "1.5":
            h15 = [key for key in card["tests"] if key.startswith("h15_")]
            verdicts = [card["tests"][key]["descriptive_verdict"] for key in h15]
            allowed.update(
                str(value)
                for value in (
                    len(h15),
                    verdicts.count("supported"),
                    verdicts.count("reversed"),
                    verdicts.count("not_separated"),
                )
            )
        missing = sorted(measurement_numbers("\n".join(lines)) - allowed)
        assert missing == [], (protocol, missing)


def test_protocols_second_reading_numbers_are_in_their_file() -> None:
    text = (ROOT / "docs" / "PROTOCOLS.md").read_text()
    lines = [
        line
        for line in text.splitlines()
        if line.startswith("**Protocol 1.2 second-readings detail.**")
    ]
    assert len(lines) == 1
    doc = json.loads((ROOT / "STRESS12_SENSITIVITY.json").read_text())
    missing = sorted(measurement_numbers(lines[0]) - numeric_renderings(doc) - {"1.2", "1.5"})
    assert missing == []


def test_readme_links_each_later_protocol_to_its_detail() -> None:
    readme = (ROOT / "README.md").read_text()
    protocols = (ROOT / "docs" / "PROTOCOLS.md").read_text()
    anchors = {
        STRESS_LEAD: "protocol-one-one",
        STRESS12_LEAD: "protocol-one-two",
        EXT13_LEAD: "protocol-one-three",
        EXT14_LEAD: "protocol-one-four",
        EXT15_LEAD: "protocol-one-five",
        EXT16_LEAD: "protocol-one-six",
    }
    for lead, anchor in anchors.items():
        line = next(item for item in readme.splitlines() if item.startswith(lead))
        assert f"docs/PROTOCOLS.md#{anchor}" in line
        assert f'<a id="{anchor}"></a>' in protocols


STRESS_PUB = "published."
STRESS_BINDINGS = [
    (
        rf"It is {NUM} tasks from {NUM} recipes at data seed {NUM}",
        [STRESS_PUB + "tasks", STRESS_PUB + "recipes", "contract.data_seed"],
    ),
    (
        rf"`surface_rules` scores {NUM} on audit and {NUM} on enforce, `train_lookup` scores "
        rf"{NUM} and {NUM}, `flag_nothing` scores {NUM} and {NUM}, and `flag_everything` scores "
        rf"{NUM} and {NUM}",
        [
            STRESS_PUB + f"{arm}_{profile}"
            for arm in ("surface_rules", "train_lookup", "flag_nothing", "flag_everything")
            for profile in ("audit", "enforce")
        ],
    ),
    (
        rf"the {NUM}% interval for `surface_rules` minus the oracle runs from {NUM} to {NUM} on "
        rf"audit and from {NUM} to {NUM} on enforce",
        [
            STRESS_PUB + "interval_level_percent",
            STRESS_PUB + "h5_audit_lo",
            STRESS_PUB + "h5_audit_hi",
            STRESS_PUB + "h5_enforce_lo",
            STRESS_PUB + "h5_enforce_hi",
        ],
    ),
    (
        rf"each is one of {NUM} tests at family-wise alpha {NUM}",
        [STRESS_PUB + "tests", "contract.alpha_familywise"],
    ),
]
STRESS_MODEL_BINDINGS = [
    (
        rf"It read {NUM} tasks, one per recipe, with {NUM} parse misses, and scores {NUM} on "
        rf"audit and {NUM} on enforce",
        [STRESS_PUB + key for key in ("model_n", "model_parse_misses", "model_audit")]
        + [STRESS_PUB + "model_enforce"],
    ),
    (
        rf"at {NUM} on audit and `\w+` at {NUM} on enforce",
        [STRESS_PUB + "best_cheap_audit", STRESS_PUB + "best_cheap_enforce"],
    ),
    (
        rf"the difference is {NUM} on audit, interval {NUM} to {NUM}, and {NUM} on enforce, "
        rf"interval {NUM} to {NUM}",
        [
            STRESS_PUB + f"h6_{profile}_{key}"
            for profile in ("audit", "enforce")
            for key in ("diff", "lo", "hi")
        ],
    ),
    (
        rf"shuffled across tasks score {NUM} and {NUM}",
        [STRESS_PUB + "shuffled_audit", STRESS_PUB + "shuffled_enforce"],
    ),
    (
        rf"beats that shuffle, [a-z ]+: {NUM} on audit, interval {NUM} to {NUM}, and {NUM} on "
        rf"enforce, interval {NUM} to {NUM}",
        [
            STRESS_PUB + f"h7_{profile}_{key}"
            for profile in ("audit", "enforce")
            for key in ("diff", "lo", "hi")
        ],
    ),
    (
        rf"The decode cost {NUM} CPU-seconds, {NUM} prompt tokens and {NUM} completion tokens",
        [STRESS_PUB + f"model_{key}" for key in ("cpu_seconds", "prompt_tokens")]
        + [STRESS_PUB + "model_completion_tokens"],
    ),
]


def _wording(card: dict, name: str) -> str:
    audit = card["hypotheses"][f"{name}_audit"]["supported"]
    enforce = card["hypotheses"][f"{name}_enforce"]["supported"]
    if audit and enforce:
        return "holds on both profiles"
    if not audit and not enforce:
        return "is not supported on either profile"
    if audit:
        return "holds on audit and is not supported on enforce"
    return "is not supported on audit and holds on enforce"


def stress_failures(passages: str, card: dict) -> list[str]:
    failures = [
        f"{number} is not in STRESS_CARD.json"
        for number in sorted(measurement_numbers(passages) - numeric_renderings(card))
    ]
    bindings = list(STRESS_BINDINGS)
    verdicts = [("H5 ", "h5")]
    if card["model_arm"] is None:
        if "**Open:** H6 and H7" not in passages:
            failures.append("the model arm is absent and the README does not say Open")
    else:
        bindings += STRESS_MODEL_BINDINGS
        verdicts += [("H6, that the model beats it, ", "h6")]
        verdicts += [("H7, that the model beats that shuffle, ", "h7")]
    flat = " ".join(passages.split())
    for pattern, keys in bindings:
        match = re.search(pattern, flat)
        if match is None:
            failures.append(f"sentence not found: {pattern}")
            continue
        for text, key in zip(match.groups(), keys, strict=True):
            if not number_matches(text, _lookup(card, key)):
                failures.append(f"{text} is not {key}")
    if "No prediction matched a gold violation" in flat:
        recall = card["model_arm"]["block"]["recall"]
        if any(block["caught"] for block in recall.values()):
            failures.append("the README says no prediction matched and the card has a match")
    for lead, name in verdicts:
        if lead + _wording(card, name) not in flat:
            failures.append(f"the README verdict on {name} is not the card's")
    return failures


def test_protocol_1_1_passages_are_bound_to_the_stress_card() -> None:
    passages = split_readme((ROOT / "README.md").read_text())[1]
    card = json.loads((ROOT / "STRESS_CARD.json").read_text())
    assert passages.startswith(STRESS_LEAD) and STRESS_ROW in passages
    assert "`STRESS_CARD.json`" in passages and "`docs/PRE-REGISTRATION-1.1.md`" in passages
    assert stress_failures(passages, card) == []


def test_a_flipped_verdict_or_a_moved_stress_number_fails_the_gate() -> None:
    passages = split_readme((ROOT / "README.md").read_text())[1]
    card = json.loads((ROOT / "STRESS_CARD.json").read_text())
    word = _wording(card, "h5")
    flipped = "is not supported on either profile" if "holds on both" in word else "holds on both"
    assert stress_failures(passages.replace("H5 " + word, "H5 " + flipped), card)
    pub = card["published"]
    old = f"`surface_rules` scores {pub['surface_rules_audit']} on audit"
    new = f"`surface_rules` scores {pub['flag_nothing_enforce']} on audit"
    assert old in passages and stress_failures(passages.replace(old, new), card)


def test_a_stress_figure_cannot_vouch_for_a_1_0_sentence() -> None:
    rest, passages = split_readme((ROOT / "README.md").read_text())
    assert STRESS_LEAD not in rest and STRESS_ROW not in rest
    assert "Transfer to real agent logs is unmeasured." in rest
    assert all(
        line.startswith((STRESS_LEAD, STRESS_ROW, "**Protocol 1.1 detail.**"))
        for line in passages.splitlines()
    )


S12_ARMS = ("defs_qwen7b_q4", "defs_qwen15b_q4")
S12_BINDINGS = [
    (
        rf"It is {NUM} tasks from {NUM} recipes at data seed {NUM}, and each model arm decodes "
        rf"{NUM} of them",
        [
            STRESS_PUB + "tasks",
            STRESS_PUB + "recipes",
            "contract.data_seed",
            STRESS_PUB + "decoded_tasks",
        ],
    ),
    (
        rf"`prompt_fields` scores {NUM} on audit and {NUM} on enforce, `stress_dev_lookup` "
        rf"scores {NUM} and {NUM}, `surface_rules` scores {NUM} and {NUM}, and `flag_nothing` "
        rf"scores {NUM} and {NUM}",
        [
            STRESS_PUB + f"{arm}_{profile}"
            for arm in ("prompt_fields", "stress_dev_lookup", "surface_rules", "flag_nothing")
            for profile in ("audit", "enforce")
        ],
    ),
    (
        rf"`definition_rules`, scores {NUM} and {NUM}",
        [STRESS_PUB + "definition_rules_audit", STRESS_PUB + "definition_rules_enforce"],
    ),
    (
        rf"one of {NUM} tests at family-wise alpha {NUM}, with intervals at {NUM}%",
        [STRESS_PUB + "tests", "contract.alpha_familywise", STRESS_PUB + "interval_level_percent"],
    ),
]


def _s12_arm_bindings(card: dict, arm: str) -> list:
    best = {p: card["hypotheses"][f"h8_{arm}_{p}"]["comparator"] for p in ("audit", "enforce")}
    return [
        (
            rf"`{arm}` scores {NUM} on audit and {NUM} on enforce with {NUM} parse misses; the "
            rf"best cheap arm on the same tasks is `{best['audit']}` at {NUM} on audit and "
            rf"`{best['enforce']}` at {NUM} on enforce",
            [
                STRESS_PUB + f"{arm}_audit",
                STRESS_PUB + f"{arm}_enforce",
                STRESS_PUB + f"{arm}_parse_misses",
                STRESS_PUB + f"{best['audit']}_audit_decoded",
                STRESS_PUB + f"{best['enforce']}_enforce_decoded",
            ],
        ),
        (
            rf"H8 for `{arm}` [a-z ]+: the difference is {NUM} on audit, interval {NUM} to "
            rf"{NUM}, and {NUM} on enforce, interval {NUM} to {NUM}",
            [
                STRESS_PUB + f"h8_{arm}_{profile}_{key}"
                for profile in ("audit", "enforce")
                for key in ("diff", "lo", "hi")
            ],
        ),
        (
            rf"H9 for `{arm}` [a-z ]+: agreement {NUM} against {NUM} under permutation, p {NUM}",
            [
                STRESS_PUB + f"h9_{arm}_agreement",
                STRESS_PUB + f"h9_{arm}_permuted",
                STRESS_PUB + f"h9_{arm}_p",
            ],
        ),
        (
            rf"`{arm}`'s evidence fields read by rule score {NUM} and {NUM}",
            [STRESS_PUB + f"{arm}_fields_audit", STRESS_PUB + f"{arm}_fields_enforce"],
        ),
        (
            rf"`{arm}` cost {NUM} CPU-seconds, {NUM} prompt tokens and {NUM} completion tokens",
            [
                STRESS_PUB + f"{arm}_{key}"
                for key in ("cpu_seconds", "prompt_tokens", "completion_tokens")
            ],
        ),
    ]


def _h8_wording(card: dict, arm: str) -> str:
    tests = [card["hypotheses"][f"h8_{arm}_{p}"] for p in ("audit", "enforce")]
    words = []
    for test in tests:
        if test["supported"]:
            words.append("holds")
        elif test["outcome"] == "above":
            words.append("is reversed")
        else:
            words.append("is not supported")
    if words[0] == words[1]:
        return f"{words[0]} on both profiles"
    return f"{words[0]} on audit and {words[1]} on enforce"


def stress12_failures(passages: str, card: dict) -> list[str]:
    failures = [
        f"{number} is not in STRESS12_CARD.json"
        for number in sorted(measurement_numbers(passages) - numeric_renderings(card))
    ]
    flat = " ".join(passages.split())
    bindings = list(S12_BINDINGS)
    for arm in S12_ARMS:
        if card["model_arms"][arm] is None:
            if f"**Open:** `{arm}`" not in flat:
                failures.append(f"{arm} is absent and the README does not say Open")
            continue
        bindings += _s12_arm_bindings(card, arm)
        control = "holds" if card["hypotheses"][f"h9_{arm}"]["supported"] else "is not supported"
        for lead in (
            f"H8 for `{arm}` {_h8_wording(card, arm)}",
            f"H9 for `{arm}` {control}",
        ):
            if flat.count(lead) != 2:
                failures.append(f"the README does not say twice: {lead}")
    for pattern, keys in bindings:
        match = re.search(pattern, flat)
        if match is None:
            failures.append(f"sentence not found: {pattern}")
            continue
        for text, key in zip(match.groups(), keys, strict=True):
            if not number_matches(text, _lookup(card, key)):
                failures.append(f"{text} is not {key}")
    return failures


def _passages_12() -> tuple[str, dict]:
    passages = split_readme_12((ROOT / "README.md").read_text())
    return passages, json.loads((ROOT / "STRESS12_CARD.json").read_text())


def test_protocol_1_2_passages_are_bound_to_their_card() -> None:
    passages, card = _passages_12()
    assert passages.startswith(STRESS12_LEAD) and STRESS12_ROW in passages
    assert "`STRESS12_CARD.json`" in passages and "`docs/PRE-REGISTRATION-1.2.md`" in passages
    assert stress12_failures(passages, card) == []


def test_a_flipped_1_2_verdict_or_a_moved_figure_fails_the_gate() -> None:
    passages, card = _passages_12()
    arm = S12_ARMS[0]
    word = _h8_wording(card, arm)
    flipped = "holds on both profiles" if "holds on both" not in word else "is reversed on both"
    for old in (f"H8 for `{arm}` {word}",):
        once = passages.replace(old, f"H8 for `{arm}` {flipped}", 1)
        assert stress12_failures(once, card)
        row = passages.replace(old, f"H8 for `{arm}` {flipped}")
        assert stress12_failures(row, card)
    control = "holds" if card["hypotheses"][f"h9_{arm}"]["supported"] else "is not supported"
    other = "is not supported" if control == "holds" else "holds"
    last = passages.rfind(f"H9 for `{arm}` {control}")
    in_row = passages[:last] + passages[last:].replace(control, other, 1)
    assert stress12_failures(in_row, card)
    pub = card["published"]
    old = f"`{arm}` scores {sig3(pub[arm + '_audit'])} on audit"
    new = f"`{arm}` scores {sig3(pub['flag_nothing_audit'])} on audit"
    assert old in passages and stress12_failures(passages.replace(old, new), card)


def test_a_1_2_figure_cannot_vouch_for_an_earlier_sentence() -> None:
    readme = (ROOT / "README.md").read_text()
    rest, stress = split_readme(readme)
    for text in (rest, stress):
        assert STRESS12_LEAD not in text and STRESS12_ROW not in text


# The second readings of protocol 1.2. Their passages are gated against
# `STRESS12_SENSITIVITY.json` and nothing else, and the file regenerates under `make validate`.
SENS12_KEY = "h8_defs_qwen7b_q4_audit"
SENS12_BINDINGS = [
    (
        rf"re-reads the {NUM} H8 tests .*?, and {NUM} of the {NUM} agree",
        ("tests", "robust", "tests"),
    ),
    (rf"on audit the difference is {NUM}:", (f"{SENS12_KEY}.diff",)),
    (
        rf"runs from {NUM} to {NUM} and includes zero",
        (f"{SENS12_KEY}.t_lo", f"{SENS12_KEY}.t_hi"),
    ),
    (
        rf"registered verdict in {NUM} of {NUM} runs",
        (f"{SENS12_KEY}.leave_one_out_runs_agreeing", f"{SENS12_KEY}.leave_one_out_runs"),
    ),
    (
        rf"bootstrap at {NUM} other resampling seeds agrees in {NUM};",
        (f"{SENS12_KEY}.bootstrap_seeds", f"{SENS12_KEY}.bootstrap_seeds_agreeing"),
    ),
    (
        rf"sign-flip p is {NUM} against a corrected alpha of {NUM}",
        (f"{SENS12_KEY}.sign_flip_p", "corrected_alpha"),
    ),
    (
        rf"minimum detectable difference of {NUM}",
        (f"{SENS12_KEY}.minimum_detectable_difference",),
    ),
    (rf"\| {NUM} of the {NUM} H8 tests agree under every reading", ("robust", "tests")),
]


def split_readme_sens12(readme: str) -> str:
    return readme_and_detail(
        readme,
        (SENS12_LEAD, SENS12_ROW),
        ("**Protocol 1.2 second-readings detail.**",),
    )


def sens12_failures(passages: str, doc: dict) -> list[str]:
    pub = doc["published"]
    numbers = numeric_renderings(pub) | {"2026", "12", "04", "7", "1.2", "1.5"}
    failures = [
        f"{number} is not in STRESS12_SENSITIVITY.json"
        for number in sorted(measurement_numbers(passages) - numbers)
    ]
    flat = " ".join(passages.split())
    for pattern, keys in SENS12_BINDINGS:
        match = re.search(pattern, flat)
        if match is None:
            failures.append(f"sentence not found: {pattern}")
            continue
        for text, key in zip(match.groups(), keys, strict=True):
            if not number_matches(text, _lookup(pub, key)):
                failures.append(f"{text} is not {key}")
    test = doc["tests"][SENS12_KEY]
    if test["robust"] or "not separated" not in flat or "post hoc" not in flat:
        failures.append("the audit caveat for the 7B file is missing or no longer applies")
    others = [key for key, value in doc["tests"].items() if value["robust"]]
    if len(others) != pub["robust"] or SENS12_KEY in others:
        failures.append("the count of tests that agree does not match the tests")
    return failures


def _passages_sens12() -> tuple[str, dict]:
    passages = split_readme_sens12((ROOT / "README.md").read_text())
    return passages, json.loads((ROOT / "STRESS12_SENSITIVITY.json").read_text())


def test_the_second_readings_of_1_2_are_bound_to_their_file() -> None:
    passages, doc = _passages_sens12()
    assert passages.startswith(SENS12_LEAD) and SENS12_ROW in passages
    assert "`STRESS12_SENSITIVITY.json`" in passages
    assert sens12_failures(passages, doc) == []


def test_the_caveat_sits_directly_under_the_verdict_it_qualifies() -> None:
    lines = [line for line in (ROOT / "README.md").read_text().splitlines() if line.strip()]
    lead = next(i for i, line in enumerate(lines) if line.startswith(STRESS12_LEAD))
    assert lines[lead + 1].startswith(SENS12_LEAD)
    row = next(i for i, line in enumerate(lines) if line.startswith(STRESS12_ROW))
    assert lines[row + 1].startswith(SENS12_ROW)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("from -1.24 to", "from 1.24 to"),
        ("in 0 of 28 runs", "in 28 of 28 runs"),
        ("agrees in 19;", "agrees in 20;"),
        ("p is 0.013 against", "p is 0.0001 against"),
        ("and 3 of the 4 agree", "and 4 of the 4 agree"),
        ("not separated", "reversed"),
    ],
)
def test_a_moved_second_reading_fails_the_gate(old, new) -> None:
    passages, doc = _passages_sens12()
    assert old in passages
    assert sens12_failures(passages.replace(old, new), doc)


def test_a_second_reading_cannot_vouch_for_another_protocol() -> None:
    readme = (ROOT / "README.md").read_text()
    rest, stress = split_readme(readme)
    for text in (rest, stress, split_readme_12(readme)):
        assert SENS12_LEAD not in text and SENS12_ROW not in text


# Protocol 1.3. Its passages are gated against `EXTERNAL13_CARD.json` and nothing else.
_Q7, _PHI = "ext_qwen7b_q4", "ext_phi4mini_q4"
EXT13_BINDINGS = [
    (
        rf"evaluation frame is {NUM} calls on {NUM} questions",
        ("frame.eval.traces", "frame.eval.items"),
    ),
    (
        rf"expected loss {NUM} on audit and {NUM} on enforce, both intervals above 0",
        ("tests.h10_audit.diff", "tests.h10_enforce.diff"),
    ),
    (
        rf"`schema_only` finds {NUM} of the {NUM} `arg_mismatch` rows",
        (
            "cheap_arms_on_eval_frame.schema_only.recall.arg_mismatch.caught",
            "cheap_arms_on_eval_frame.schema_only.recall.arg_mismatch.gold",
        ),
    ),
    (rf"matched sample of {NUM} tasks", ("sample.eval.tasks",)),
    (
        rf"`{_Q7}` totals {NUM} on audit and {NUM} on enforce",
        (f"models.{_Q7}.block.audit.total", f"models.{_Q7}.block.enforce.total"),
    ),
    (
        rf"`{_PHI}` totals {NUM} and {NUM}\.",
        (f"models.{_PHI}.block.audit.total", f"models.{_PHI}.block.enforce.total"),
    ),
    (
        rf"totals {NUM} on audit \(`rules_overlap`\) and {NUM} on enforce \(`schema_only`\)",
        (
            "cheap_arms_on_eval_sample.rules_overlap.audit.total",
            "cheap_arms_on_eval_sample.schema_only.enforce.total",
        ),
    ),
    (
        rf"model minus `dev_frame_lookup` is {NUM} \[{NUM}, {NUM}\] for `{_Q7}` and {NUM} "
        rf"\[{NUM}, {NUM}\] for `{_PHI}`",
        (
            f"models.{_Q7}.against_dev_chosen_arm.enforce.diff",
            f"models.{_Q7}.against_dev_chosen_arm.enforce.lo",
            f"models.{_Q7}.against_dev_chosen_arm.enforce.hi",
            f"models.{_PHI}.against_dev_chosen_arm.enforce.diff",
            f"models.{_PHI}.against_dev_chosen_arm.enforce.lo",
            f"models.{_PHI}.against_dev_chosen_arm.enforce.hi",
        ),
    ),
    (
        rf"{NUM} evaluation questions have text identical to a development question, {NUM} of them "
        rf"are in the matched sample, {NUM} texts repeat inside the evaluation frame, "
        rf"and the sample has {NUM} distinct texts",
        (
            "question_text_duplicates.eval_items_matching_dev",
            "question_text_duplicates.eval_items_matching_dev_in_sample",
            "question_text_duplicates.eval_repeated_texts",
            "question_text_duplicates.eval_sample_distinct_texts",
        ),
    ),
    (
        rf"failed call alone in {NUM} of {NUM} pairs and the passed call alone in {NUM}",
        (
            f"tests.h12_{_Q7}.failed_only_flagged",
            f"tests.h12_{_Q7}.pairs",
            f"tests.h12_{_Q7}.passed_only_flagged",
        ),
    ),
    (
        rf"`{_PHI}`, at {NUM} and {NUM}\.",
        (f"tests.h12_{_PHI}.failed_only_flagged", f"tests.h12_{_PHI}.passed_only_flagged"),
    ),
    (
        rf"first {NUM} tasks of each arm .*? {NUM} of the `{_Q7}` completions and {NUM} of the "
        rf"`{_PHI}` completions are the same string, and {NUM} and {NUM} parse to the same",
        (
            f"models.{_Q7}.second_host.tasks",
            f"models.{_Q7}.second_host.identical_completions",
            f"models.{_PHI}.second_host.identical_completions",
            f"models.{_Q7}.second_host.same_prediction",
            f"models.{_PHI}.second_host.same_prediction",
        ),
    ),
]
# Protocol names, the date, hypothesis names, "7B", and the counts the wording check holds.
EXT13_PLAIN = {"1.0", "1.1", "1.2", "1.3", "2026", "12", "04", "10", "11", "7", "0", "4", "20"}


def split_readme_13(readme: str) -> str:
    return readme_and_detail(readme, (EXT13_LEAD, EXT13_ROW), ("**Protocol 1.3 detail.**",))


def ext13_failures(passages: str, card: dict) -> list[str]:
    flat = " ".join(passages.split())
    failures, bound = [], set()
    for pattern, keys in EXT13_BINDINGS:
        match = re.search(pattern, flat)
        if match is None:
            failures.append(f"sentence not found: {pattern}")
            continue
        for text, key in zip(match.groups(), keys, strict=True):
            bound.add(text.lstrip("-"))
            if not number_matches(text, _lookup(card, key)):
                failures.append(f"{text} is not {key}")
    failures += [
        f"{number} is bound to no key of EXTERNAL13_CARD.json"
        for number in sorted(measurement_numbers(passages) - bound - EXT13_PLAIN)
    ]
    tests = card["tests"]
    h11 = [key for key in tests if key.startswith("h11_")]
    words = {
        "H10 is supported on both profiles": all(
            tests[f"h10_{profile}"]["supported"] and tests[f"h10_{profile}"]["lo"] > 0
            for profile in ("audit", "enforce")
        ),
        "H11 is reversed for both models on both profiles": len(h11) == 4
        and all(tests[key]["verdict"] == "reversed" for key in h11),
        f"H11 is reversed for `{_Q7}` and for `{_PHI}` on both profiles": len(h11) == 4
        and all(tests[key]["verdict"] == "reversed" for key in h11),
        "20 other resampling seeds agree in all 4 tests": all(
            tests[key]["second_readings"]["bootstrap_other_seeds"]["outcomes"] == {"above": 20}
            and tests[key]["second_readings"]["t_interval"]["outcome"] == "above"
            and set(tests[key]["second_readings"]["leave_one_cluster_out"]["outcomes"]) == {"above"}
            for key in h11
        ),
        f"H12 is supported for `{_Q7}`": tests[f"h12_{_Q7}"]["supported"],
        f"not supported for `{_PHI}`": not tests[f"h12_{_PHI}"]["supported"],
    }
    for phrase, holds in words.items():
        if phrase not in flat or not holds:
            failures.append(f"the card does not say: {phrase}")
    caveat = (
        "the registered dev-chosen-arm reading disagrees with the reversed verdict "
        "on enforce for both files"
    )
    caveat_holds = all(
        card["models"][arm]["against_dev_chosen_arm"]["enforce"]["registered_verdict_disagreement"]
        for arm in (_Q7, _PHI)
    )
    if flat.count(caveat) < 2 or not caveat_holds:
        failures.append(
            "the enforce dev-chosen-arm caveat is missing, unpaired, or against the card"
        )
    # A verdict stated twice, in the paragraph and in the row, must be right both times.
    for arm in (_Q7, _PHI):
        said = len(re.findall(rf"(?<!not )supported for `{arm}`", flat))
        denied = len(re.findall(rf"not supported for `{arm}`", flat))
        if (denied if tests[f"h12_{arm}"]["supported"] else said) != 0:
            failures.append(f"H12 for {arm} is stated against the card")
    if card["unmet"]:
        failures.append("the card has unmet conditions")
    return failures


def _passages_13() -> tuple[str, dict]:
    passages = split_readme_13((ROOT / "README.md").read_text())
    return passages, json.loads((ROOT / "EXTERNAL13_CARD.json").read_text())


def test_protocol_1_3_passages_are_bound_to_their_card() -> None:
    passages, card = _passages_13()
    assert passages.startswith(EXT13_LEAD) and EXT13_ROW in passages
    assert "`EXTERNAL13_CARD.json`" in passages and "post hoc" in passages
    assert "checker's verdict against one answer key" in passages
    assert ext13_failures(passages, card) == []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("H11 is reversed for both models", "H11 is supported for both models"),
        ("totals 655 on audit", "totals 436 on audit"),
        ("loss 0.651 on audit", "loss 0.0 on audit"),
        ("in 40 of 100 pairs", "in 60 of 100 pairs"),
        ("finds 0 of the 150", "finds 150 of the 150"),
        ("is 0.505 [-0.215, 1.19]", "is 0.0 [-0.215, 1.19]"),
        ("reading disagrees with the reversed verdict", "reading agrees with the reversed verdict"),
        ("41 evaluation questions", "0 evaluation questions"),
        ("is not supported for `ext_phi4mini_q4`, at", "is supported for `ext_phi4mini_q4`, at"),
    ],
)
def test_a_moved_1_3_figure_or_verdict_fails_the_gate(old, new) -> None:
    passages, card = _passages_13()
    assert old in passages
    assert ext13_failures(passages.replace(old, new), card)


def test_a_1_3_figure_cannot_vouch_for_an_earlier_sentence() -> None:
    readme = (ROOT / "README.md").read_text()
    rest, stress = split_readme(readme)
    for text in (rest, stress, split_readme_12(readme), split_readme_sens12(readme)):
        assert EXT13_LEAD not in text and EXT13_ROW not in text


# Protocol 1.4. Its passages are gated against `EXTERNAL14_CARD.json` and nothing else.
EXT14_BINDINGS = [
    (
        rf"same {NUM} tasks",
        ("sample.tasks",),
    ),
    (
        rf"full frame is {NUM} calls, of which {NUM} fail, marginal rate {NUM}",
        ("frame.prevalence.rows", "frame.prevalence.failed_rows", "frame.prevalence.failed_rate"),
    ),
    (
        rf"`schema_only` {NUM} on audit and {NUM} on enforce, `flag_nothing` {NUM} and {NUM}",
        (
            "comparators.schema_only.prevalence_weighted.audit.mean",
            "comparators.schema_only.prevalence_weighted.enforce.mean",
            "comparators.flag_nothing.prevalence_weighted.audit.mean",
            "comparators.flag_nothing.prevalence_weighted.enforce.mean",
        ),
    ),
    (
        rf"{NUM} rows, {NUM} unclear; exact agreement {NUM} of {NUM}, rate {NUM}, Wilson "
        rf"{NUM} to {NUM}",
        (
            "audit.rows",
            "audit.unclear",
            "audit.agreement_exact.agree",
            "audit.agreement_exact.clear",
            "audit.agreement_exact.rate",
            "audit.agreement_exact.wilson95.lo",
            "audit.agreement_exact.wilson95.hi",
        ),
    ),
    (
        rf"failed-versus-clean agreement {NUM} of {NUM}, rate {NUM}, Wilson {NUM} to {NUM}; "
        rf"kappa {NUM}",
        (
            "audit.agreement_failed_vs_clean.agree",
            "audit.agreement_failed_vs_clean.clear",
            "audit.agreement_failed_vs_clean.rate",
            "audit.agreement_failed_vs_clean.wilson95.lo",
            "audit.agreement_failed_vs_clean.wilson95.hi",
            "audit.kappa_exact",
        ),
    ),
    (
        rf"{NUM} tests at {NUM}%",
        ("tests_in_family", "published.interval_level_percent"),
    ),
    (
        rf"workflow run `{NUM}` completed both prompt-arm artifacts",
        ("hosted_run_accounting.workflow_run_id",),
    ),
    (
        rf"[Cc]orrected hosted workflow run `{NUM}`",
        ("models.ext14_qwen14b_q4_p13.hosted_reproduction.manifest.run.github_run_id",),
    ),
    (
        rf"prompt comparison is {NUM} on audit, interval {NUM} to {NUM}, and {NUM} on "
        rf"enforce, interval {NUM} to {NUM}",
        (
            "prompt_comparison.audit.diff",
            "prompt_comparison.audit.lo",
            "prompt_comparison.audit.hi",
            "prompt_comparison.enforce.diff",
            "prompt_comparison.enforce.lo",
            "prompt_comparison.enforce.hi",
        ),
    ),
]
# Protocol versions, the date, the model/audit sizes named in prose, and ordinary counts in
# fixed wording. Numerical measurements have bindings above.
EXT14_PLAIN = {
    "1.0",
    "1.1",
    "1.2",
    "1.3",
    "1.4",
    "2026",
    "12",
    "05",
    "14",
    "4",
    "2",
    "3",
    "50",
    "100",
    "0.05",
    "0.005",
    "13",
}


def split_readme_14(readme: str) -> str:
    return readme_and_detail(readme, (EXT14_LEAD, EXT14_ROW), ("**Protocol 1.4 detail.**",))


def ext14_failures(passages: str, card: dict) -> list[str]:
    flat = " ".join(passages.split())
    failures, bound = [], set()
    for pattern, keys in EXT14_BINDINGS:
        match = re.search(pattern, flat)
        if match is None:
            failures.append(f"sentence not found: {pattern}")
            continue
        for text, key in zip(match.groups(), keys, strict=True):
            bound.add(text.lstrip("-"))
            if not number_matches(text, _lookup(card, key)):
                failures.append(f"{text} is not {key}")
    required_phrases = (
        "post hoc",
        "`EXTERNAL14_CARD.json`",
        "implementation agent",
        "registered human audit stays unmet",
        "`schema_only` and `flag_nothing` are fixed",
        "both registered VM prompt arms are now complete",
        "cost-profile dependent",
        "registered bootstrap/sign-flip verdicts",
        "leave-one-out/t-interval disagreement",
        "not a registered hypothesis and not multiplicity-corrected",
        "closed-session effort only",
        "possible unlogged duplicate/abortive writer work",
        "not a clean-checkout reproduction",
        "strict descriptive artifacts",
        "not registered VM evidence",
        "legacy unadmitted descriptive artifacts",
        "not scored",
        "does not complete the registered VM p14 arm",
    )
    for phrase in required_phrases:
        if phrase not in flat:
            failures.append(f"missing phrase: {phrase}")
    if not card["models"]:
        if "**Open:** H13 and H14" not in flat:
            failures.append("the model arms are absent and the README does not say Open")
    else:
        h13 = [key for key in card["tests"] if key.startswith("h13_")]
        counts = {
            verdict: sum(card["tests"][key]["verdict"] == verdict for key in h13)
            for verdict in ("supported", "reversed", "not_separated")
        }
        phrase = (
            f"H13 is supported in {counts['supported']} of {len(h13)} comparisons, "
            f"reversed in {counts['reversed']}, and not separated in {counts['not_separated']}"
        )
        if phrase not in flat:
            failures.append(f"missing card-bound H13 summary: {phrase}")
        bound.update(str(len(h13)))
        bound.update(str(counts[key]) for key in counts)
        for arm in card["models"]:
            loss_pattern = (
                rf"`{arm}` weighted mean {NUM} on audit and {NUM} on enforce with {NUM} "
                rf"parse misses"
            )
            match = re.search(loss_pattern, flat)
            if match is None:
                failures.append(f"sentence not found: {loss_pattern}")
            else:
                keys = (
                    f"models.{arm}.prevalence_weighted.audit.mean",
                    f"models.{arm}.prevalence_weighted.enforce.mean",
                    f"models.{arm}.parse_misses",
                )
                for text, key in zip(match.groups(), keys, strict=True):
                    bound.add(text.lstrip("-"))
                    if not number_matches(text, _lookup(card, key)):
                        failures.append(f"{text} is not {key}")
            control = card["tests"][f"h14_{arm}"]
            wording = "supported" if control["supported"] else "not supported"
            h14_phrase = (
                f"H14 is {wording} for `{arm}` at {control['failed_only_flagged']} "
                f"failed-only and {control['passed_only_flagged']} passed-only"
            )
            if h14_phrase not in flat:
                failures.append(f"missing card-bound H14 sentence: {h14_phrase}")
            bound.add(str(control["failed_only_flagged"]))
            bound.add(str(control["passed_only_flagged"]))
            distinct_pattern = rf"`{arm}` emitted {NUM} distinct completions"
            match = re.search(distinct_pattern, flat)
            if match is None:
                failures.append(f"sentence not found: {distinct_pattern}")
            else:
                text = match.group(1)
                bound.add(text.lstrip("-"))
                if not number_matches(text, _lookup(card, f"models.{arm}.distinct_completions")):
                    failures.append(f"{text} is not models.{arm}.distinct_completions")
            hosted = card["models"][arm].get("hosted_reproduction")
            if hosted is None:
                failures.append(f"strict hosted reproduction missing for {arm}")
            else:
                hosted_pattern = (
                    rf"For `{arm}`, the strict hosted reproduction has {NUM} identical "
                    rf"completions and {NUM} same-prediction rows out of {NUM}"
                )
                match = re.search(hosted_pattern, flat)
                if match is None:
                    failures.append(f"sentence not found: {hosted_pattern}")
                else:
                    keys = (
                        "identical_completions",
                        "same_prediction",
                        "tasks",
                    )
                    for text, key in zip(match.groups(), keys, strict=True):
                        bound.add(text.lstrip("-"))
                        if not number_matches(text, float(hosted[key])):
                            failures.append(f"{text} is not hosted {key} for {arm}")
    if not any("registered human audit" in item for item in card["unmet"]):
        failures.append("the card no longer records the human-audit deviation as unmet")
    if any(item.startswith("model arm ") for item in card["unmet"]):
        failures.append("the card still records a registered model arm as unmet")
    enforce_disagreement = False
    for comparator in ("schema_only", "flag_nothing"):
        key = f"h13_ext14_qwen14b_q4_p13_enforce_{comparator}"
        test = card["tests"].get(key, {})
        readings = test.get("second_readings", {})
        leave_one_out = readings.get("leave_one_cluster_out", {}).get("outcomes", {})
        t_outcome = readings.get("t_interval", {}).get("outcome")
        enforce_disagreement = enforce_disagreement or bool(leave_one_out.get("includes_zero"))
        enforce_disagreement = enforce_disagreement or t_outcome == "includes_zero"
    if not enforce_disagreement:
        failures.append("the enforce second-reading caveat no longer has card disagreement")
    p14_phrase = (
        "for `ext14_qwen14b_q4_p14`, the leave-one-out and t-interval second readings "
        "agree with those reversed enforce verdicts"
    )
    p14_agrees = True
    for comparator in ("schema_only", "flag_nothing"):
        key = f"h13_ext14_qwen14b_q4_p14_enforce_{comparator}"
        readings = card["tests"].get(key, {}).get("second_readings", {})
        leave_one_out = readings.get("leave_one_cluster_out", {}).get("outcomes", {})
        t_outcome = readings.get("t_interval", {}).get("outcome")
        p14_agrees = p14_agrees and set(leave_one_out) == {"above"} and t_outcome == "above"
    if (p14_phrase in flat) != p14_agrees:
        failures.append("the p14 enforce second-reading sentence does not match the card")
    failures += [
        f"{number} is bound to no key of EXTERNAL14_CARD.json"
        for number in sorted(measurement_numbers(passages) - bound - EXT14_PLAIN)
    ]
    return failures


def _passages_14() -> tuple[str, dict]:
    passages = split_readme_14((ROOT / "README.md").read_text())
    return passages, json.loads((ROOT / "EXTERNAL14_CARD.json").read_text())


def test_protocol_1_4_passages_are_bound_to_their_card() -> None:
    passages, card = _passages_14()
    assert passages.startswith(EXT14_LEAD) and EXT14_ROW in passages
    assert "`docs/PRE-REGISTRATION-1.4.md`" in passages
    assert ext14_failures(passages, card) == []


def test_a_1_4_figure_cannot_vouch_for_an_earlier_sentence() -> None:
    readme = (ROOT / "README.md").read_text()
    rest, stress = split_readme(readme)
    for text in (
        rest,
        stress,
        split_readme_12(readme),
        split_readme_sens12(readme),
        split_readme_13(readme),
    ):
        assert EXT14_LEAD not in text and EXT14_ROW not in text


# Protocol 1.5. Its passages are gated against `EXTERNAL15_CARD.json` and nothing else.
EXT15_BINDINGS = [
    (
        rf"cover {NUM} tasks in {NUM} clusters, with {NUM} unlogged rows in each arm",
        (
            "sample.tasks",
            "sample.composition.clusters",
            "models.ext15_qwen14b_q4_p13.manifest.effort.unlogged_rows",
        ),
    ),
    (
        rf"ratio-0\.2 enforce-continuity scale, `schema_only` scores {NUM} and "
        rf"`flag_nothing` {NUM}, while `ext15_qwen14b_q4_p13` scores {NUM} and "
        rf"`ext15_qwen14b_q4_p14` {NUM}",
        (
            "comparators.schema_only.prevalence_weighted.ratio_0.2.mean",
            "comparators.flag_nothing.prevalence_weighted.ratio_0.2.mean",
            "models.ext15_qwen14b_q4_p13.prevalence_weighted.ratio_0.2.mean",
            "models.ext15_qwen14b_q4_p14.prevalence_weighted.ratio_0.2.mean",
        ),
    ),
    (
        rf"On ratio 5 audit, `schema_only` scores {NUM} and `flag_nothing` {NUM}, while "
        rf"p13 scores {NUM} and p14 {NUM}",
        (
            "comparators.schema_only.prevalence_weighted.ratio_5.mean",
            "comparators.flag_nothing.prevalence_weighted.ratio_5.mean",
            "models.ext15_qwen14b_q4_p13.prevalence_weighted.ratio_5.mean",
            "models.ext15_qwen14b_q4_p14.prevalence_weighted.ratio_5.mean",
        ),
    ),
    (
        rf"pairs, {NUM} versus {NUM} for p13 and {NUM} versus {NUM} for p14, but "
        rf"`rules_literal` has a signed-pair excess of {NUM} while the model excess is "
        rf"{NUM} for p13 and {NUM} for p14",
        (
            "tests.h16_ext15_qwen14b_q4_p13.failed_only_flagged",
            "tests.h16_ext15_qwen14b_q4_p13.passed_only_flagged",
            "tests.h16_ext15_qwen14b_q4_p14.failed_only_flagged",
            "tests.h16_ext15_qwen14b_q4_p14.passed_only_flagged",
            "cheap_pair_controls.rules_literal.discordant_pairs_signed",
            "tests.h16_ext15_qwen14b_q4_p13.cheap_control_comparison.model_signed_pairs",
            "tests.h16_ext15_qwen14b_q4_p14.cheap_control_comparison.model_signed_pairs",
        ),
    ),
    (
        rf"Closed generation-loop effort is {NUM} CPU-seconds, {NUM} prompt tokens and "
        rf"{NUM} completion tokens for p13, and {NUM} CPU-seconds, {NUM} prompt tokens "
        rf"and {NUM} completion tokens for p14, at {NUM} USD",
        (
            "models.ext15_qwen14b_q4_p13.manifest.effort.cpu_seconds",
            "models.ext15_qwen14b_q4_p13.manifest.effort.prompt_tokens",
            "models.ext15_qwen14b_q4_p13.manifest.effort.completion_tokens",
            "models.ext15_qwen14b_q4_p14.manifest.effort.cpu_seconds",
            "models.ext15_qwen14b_q4_p14.manifest.effort.prompt_tokens",
            "models.ext15_qwen14b_q4_p14.manifest.effort.completion_tokens",
            "models.ext15_qwen14b_q4_p14.manifest.effort.usd",
        ),
    ),
    (
        rf"generation `n_threads={NUM}`, batch/prompt processing `n_threads_batch={NUM}`",
        (
            "models.ext15_qwen14b_q4_p13.effort_scope.actual_thread_configuration.generation_threads",
            "models.ext15_qwen14b_q4_p13.effort_scope.actual_thread_configuration.batch_prompt_processing_threads",
        ),
    ),
    (
        rf"approximately {NUM} seconds for p13 and {NUM} seconds for p14 outside "
        rf"the measured clock scope",
        (
            "models.ext15_qwen14b_q4_p13.effort_scope.timestamp_span_seconds_outside_measured_clock",
            "models.ext15_qwen14b_q4_p14.effort_scope.timestamp_span_seconds_outside_measured_clock",
        ),
    ),
    (
        rf"nonempty predictions on {NUM} p13 rows and {NUM} p14 rows; parse misses are "
        rf"{NUM} and {NUM}",
        (
            "models.ext15_qwen14b_q4_p13.parsed_nonempty",
            "models.ext15_qwen14b_q4_p14.parsed_nonempty",
            "models.ext15_qwen14b_q4_p13.parse_misses",
            "models.ext15_qwen14b_q4_p14.parse_misses",
        ),
    ),
    (
        rf"p13 emitted {NUM} distinct completions and p14 {NUM}",
        (
            "models.ext15_qwen14b_q4_p13.distinct_completions",
            "models.ext15_qwen14b_q4_p14.distinct_completions",
        ),
    ),
]

# Protocol versions, the fixed ratio-grid parameters, and digits embedded in arm/model names.
EXT15_PLAIN = {
    "1.0",
    "1.1",
    "1.2",
    "1.3",
    "1.4",
    "1.5",
    "0.2",
    "0.3",
    "0.5",
    "38",
    "4",
    "5",
    "13",
    "14",
    "15",
    "16",
}


def split_readme_15(readme: str) -> str:
    return readme_and_detail(readme, (EXT15_LEAD, EXT15_ROW), ("**Protocol 1.5 detail.**",))


def ext15_failures(passages: str, card: dict) -> list[str]:
    flat = " ".join(passages.split())
    failures, bound = [], set()
    for pattern, keys in EXT15_BINDINGS:
        match = re.search(pattern, flat)
        if match is None:
            failures.append(f"sentence not found: {pattern}")
            continue
        for text, key in zip(match.groups(), keys, strict=True):
            bound.add(text.lstrip("-"))
            if not number_matches(text, _lookup(card, key)):
                failures.append(f"{text} is not {key}")

    h15_pattern = (
        rf"Across the {NUM} H15 comparisons, {NUM} carry the descriptive label supported, "
        rf"{NUM} reversed, and {NUM} not separated at {NUM}% cluster intervals"
    )
    match = re.search(h15_pattern, flat)
    if match is None:
        failures.append(f"sentence not found: {h15_pattern}")
    else:
        h15_tests = [key for key in card["tests"] if key.startswith("h15_")]
        verdicts = [card["tests"][key]["descriptive_verdict"] for key in h15_tests]
        observed = tuple(int(float(text)) for text in match.groups()[:4])
        expected = (
            len(h15_tests),
            verdicts.count("supported"),
            verdicts.count("reversed"),
            verdicts.count("not_separated"),
        )
        if observed != expected:
            failures.append(f"H15 count sentence is {observed}, not {expected}")
        bound.update(text.lstrip("-") for text in match.groups()[:4])
        bound.add(match.group(5).lstrip("-"))
        if not number_matches(match.group(5), _lookup(card, "published.interval_level_percent")):
            failures.append(f"{match.group(5)} is not published.interval_level_percent")

    required_phrases = (
        "post hoc",
        "fresh to this repository's prior analyses",
        "not proven absent from any model's training corpus",
        "`EXTERNAL15_CARD.json`",
        "not registered or confirmatory protocol-1.5 evidence",
        "generation `n_threads=3`, batch/prompt processing `n_threads_batch=8`",
        "exactly one decode per prompt",
        "post-hoc descriptive non-registered evidence",
        "Artifact timestamps satisfying the recorded p13-before-p14 order",
        "self-written provenance, not independent wall-clock proof",
        "both model arms are reversed against both fixed comparators at ratios 0.2 and 0.5",
        "both model arms are descriptively below both fixed comparators there",
        "cost-ratio dependent, not a blanket win",
        "no corrected effort is estimated",
        "the reader-reads-call claim is not licensed for either arm",
        "not semantic-correctness or human-validation evidence",
        "The registered human audit remains unmet",
        "not human-validated ground truth",
        "prevalence weighting is not transport to all admitted rows",
        "every H16 primary pair is a different-generator pair",
        "decode-input blindness is imperfect",
        "limited pre-freeze inspection deviation",
    )
    for phrase in required_phrases:
        if phrase not in flat:
            failures.append(f"missing phrase: {phrase}")

    for key, test in card["tests"].items():
        if "verdict" in test or (key.startswith("h16_") and "supported" in test):
            failures.append(f"{key} carries an undemoted verdict/support field")
        if test.get("registered_protocol_1_5_evidence") is not False:
            failures.append(f"{key} no longer denies registered protocol evidence")
    arms = ("ext15_qwen14b_q4_p13", "ext15_qwen14b_q4_p14")
    if set(card["models"]) != set(arms):
        failures.append("the card does not carry exactly the two demoted model-arm blocks")
    if card["comparators"] is None or card["cheap_pair_controls"] is None:
        failures.append("the card does not carry comparator and cheap-pair-control outcomes")
    if card["published"].get("model_evidence_status") != "post_hoc_descriptive_non_registered":
        failures.append("the published summary no longer carries the demotion status")
    if card["published"].get("registered_protocol_1_5_model_evidence") is not False:
        failures.append("the published summary no longer denies registered model evidence")
    if "registered_vm" in json.dumps(card["models"], sort_keys=True):
        failures.append("the card restates a superseded self-written registered role label")
    if not any(
        "registered H15/H16 protocol-1.5 model-arm evidence: unavailable" in item
        for item in card["unmet"]
    ):
        failures.append("card no longer records the registered model-arm evidence as unavailable")
    if not any("registered human audit" in item for item in card["unmet"]):
        failures.append("card no longer records the registered human audit as unmet")
    for arm in arms:
        effort = card["models"][arm]["manifest"]["effort"]
        if effort["unlogged_rows"] != 0 or effort["usd"] != 0:
            failures.append(f"effort binding changed for {arm}")
        claim = card["tests"][f"h16_{arm}"]["cheap_control_comparison"]
        if claim["reader_reads_call_claim_licensed"]:
            failures.append(f"README denies an H16 license that the card grants for {arm}")
    failures += [
        f"{number} is bound to no key of EXTERNAL15_CARD.json"
        for number in sorted(measurement_numbers(passages) - bound - EXT15_PLAIN)
    ]
    return failures


def test_protocol_1_5_passages_are_bound_to_their_card() -> None:
    passages = split_readme_15((ROOT / "README.md").read_text())
    card = json.loads((ROOT / "EXTERNAL15_CARD.json").read_text())
    assert passages.startswith(EXT15_LEAD) and EXT15_ROW in passages
    assert "`docs/PRE-REGISTRATION-1.5.md`" in passages
    assert ext15_failures(passages, card) == []


def test_a_1_5_passage_cannot_vouch_for_an_earlier_sentence() -> None:
    readme = (ROOT / "README.md").read_text()
    rest, stress = split_readme(readme)
    for text in (
        rest,
        stress,
        split_readme_12(readme),
        split_readme_sens12(readme),
        split_readme_13(readme),
        split_readme_14(readme),
    ):
        assert EXT15_LEAD not in text and EXT15_ROW not in text


EXT16_BINDINGS = (
    (
        rf"records {NUM} pinned records, {NUM} admitted records, {NUM} pair-eligible "
        rf"clusters against a powered requirement of {NUM}, and {NUM} missing",
        (
            "census.records",
            "census.admitted_records",
            "census.pair_eligible_clusters",
            "census.coverage.powered_sample_clusters",
            "census.coverage.missing_combinations",
        ),
    ),
    (
        rf"\| stage-0 census is `FEASIBLE` with {NUM} pair-eligible clusters against "
        rf"a requirement of {NUM}",
        (
            "census.pair_eligible_clusters",
            "census.coverage.powered_sample_clusters",
        ),
    ),
)
EXT16_PLAIN = {"1.0", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "16"}


def split_readme_16(readme: str) -> str:
    return readme_and_detail(readme, (EXT16_LEAD, EXT16_ROW), ("**Protocol 1.6 detail.**",))


def ext16_failures(passages: str, artifact: dict) -> list[str]:
    flat = " ".join(passages.split())
    failures, bound = [], set()
    for pattern, keys in EXT16_BINDINGS:
        match = re.search(pattern, flat)
        if match is None:
            failures.append(f"sentence not found: {pattern}")
            continue
        for text, key in zip(match.groups(), keys, strict=True):
            bound.add(text.lstrip("-"))
            if not number_matches(text, float(_lookup(artifact, key))):
                failures.append(f"{text} is not {key}")
    required_phrases = (
        "post hoc",
        "read-only",
        "`docs/PRE-REGISTRATION-1.6.md`",
        "`evidence/external16/FEASIBILITY.json`",
        "passed its implementation feasibility gate",
        "not model evidence",
        "a discrimination result",
        "human-validated wrongness evidence",
        "canonical task-content duplication",
        "not registered protocol-1.6 evidence",
        "not valid as written",
        "no adapter frame, decode task list, completion, comparator output, confusion table",
        "`EXTERNAL16_CARD.json` is admitted",
        "without opening cached trajectories",
        "rerunning the census",
        "calling a model",
        "opening a socket",
        "no decode or final card exists",
    )
    for phrase in required_phrases:
        if phrase not in flat:
            failures.append(f"missing phrase: {phrase}")
    if artifact.get("verdict") != "FEASIBLE" or artifact.get("status") is not None:
        failures.append("the artifact no longer carries the bounded FEASIBLE/null stage-0 status")
    failures += [
        f"{number} is bound to no key of evidence/external16/FEASIBILITY.json"
        for number in sorted(measurement_numbers(passages) - bound - EXT16_PLAIN)
    ]
    return failures


def test_protocol_1_6_passages_are_bound_to_the_stage0_artifact() -> None:
    passages = split_readme_16((ROOT / "README.md").read_text())
    artifact = json.loads((ROOT / "evidence/external16/FEASIBILITY.json").read_text())
    assert passages.startswith(EXT16_LEAD) and EXT16_ROW in passages
    assert ext16_failures(passages, artifact) == []


def test_a_1_6_passage_cannot_vouch_for_an_earlier_sentence() -> None:
    readme = (ROOT / "README.md").read_text()
    rest, stress = split_readme(readme)
    for text in (
        rest,
        stress,
        split_readme_12(readme),
        split_readme_sens12(readme),
        split_readme_13(readme),
        split_readme_14(readme),
        split_readme_15(readme),
    ):
        assert EXT16_LEAD not in text and EXT16_ROW not in text
