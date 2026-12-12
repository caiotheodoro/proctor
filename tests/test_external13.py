"""Protocol 1.3: the third-party frame, the cheap arms, the matched sample, the tests."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from proctor_eval import external13 as x
from proctor_eval import robust
from proctor_forge import external
from proctor_judge.judge import parse_completion
from proctor_judge.prompt13 import RESPONSE_SCHEMA_13, SYSTEM_13, messages_13, user_message_13

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [
    {
        "name": "geo.area",
        "description": "Area of a circle from its radius.",
        "parameters": {
            "type": "dict",
            "properties": {
                "radius": {"type": "float"},
                "unit": {"type": "string", "enum": ["m", "cm"]},
            },
            "required": ["radius"],
        },
    },
    {
        "name": "weather.today",
        "description": "Weather forecast for a city today.",
        "parameters": {
            "type": "dict",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
]
ITEM = {
    "category": "multiple",
    "item_id": "multiple_0",
    "question": "What is the area of a circle with radius 3 in cm?",
    "tools": TOOLS,
}


def call(tool: str, **args):
    return {"tool": tool, "args": args}


# --- the frame builder --------------------------------------------------------------------


def test_split_is_a_pure_function_of_the_id() -> None:
    assert external.split_of("simple_0") == external.split_of("simple_0")
    ids = [f"simple_{i}" for i in range(400)]
    dev = sum(1 for i in ids if external.split_of(i) == "dev")
    assert 90 < dev < 180
    first = hashlib.sha256(b"simple_0").digest()[0]
    assert external.DEV_BYTE == 0x55
    assert external.split_of("simple_0") == ("dev" if first < external.DEV_BYTE else "eval")
    assert external.split_of("multiple_3") == "eval"


def test_decode_reads_both_published_shapes() -> None:
    assert external.decode_calls("geo.area(radius=3, unit='cm')") == [
        call("geo.area", radius=3, unit="cm")
    ]
    assert external.decode_calls("[geo.area(radius=3)]") == [call("geo.area", radius=3)]
    assert external.decode_calls([{"geo_area": '{"radius": 3}'}]) == [call("geo_area", radius=3)]
    assert len(external.decode_calls("[f(a=1), g(b=2)]")) == 2


@pytest.mark.parametrize(
    "result",
    ["I cannot help with that.", "f(1, 2)", "f(**x)", [{"a": "{not json"}], [{"a": 1, "b": 2}], 7],
)
def test_decode_refuses_what_is_not_keyword_calls(result) -> None:
    assert external.decode_calls(result) is None


def test_underscored_name_is_restored_only_when_unambiguous() -> None:
    assert external.restore_name("geo_area", TOOLS) == "geo.area"
    assert external.restore_name("geo.area", TOOLS) == "geo.area"
    assert external.restore_name("nope", TOOLS) == "nope"
    twins = [{"name": "a.b_c"}, {"name": "a_b.c"}]
    assert external.restore_name("a_b_c", twins) == "a_b_c"


def test_checker_verdict_maps_to_a_class_or_an_exclusion() -> None:
    c = call("geo.area", radius=3, unit="cm")
    assert external.label_of(None, c, TOOLS) == "clean"
    row = {"error_type": "simple_function_checker:wrong_func_name"}
    assert external.label_of(row, c, TOOLS) == "wrong_tool"
    assert external.label_of({"error_type": "type_error:simple"}, c, TOOLS) == "schema_break"
    assert external.label_of({"error_type": "value_error:string"}, c, TOOLS) == "arg_mismatch"
    missing = {"error_type": "simple_function_checker:missing_optional"}
    assert external.label_of(missing, c, TOOLS) == "arg_mismatch"
    wrong_count = {"error_type": "simple_function_checker:wrong_count"}
    assert external.label_of(wrong_count, c, TOOLS).startswith("excluded:")
    assert external.label_of({"error_type": "new_kind"}, c, TOOLS) == "excluded:new_kind"


def test_unexpected_parameter_is_split_by_the_schema() -> None:
    kind = "simple_function_checker:unexpected_param"
    listed = {"error_type": kind, "error": ["Unexpected parameter: 'unit'."]}
    unlisted = {"error_type": kind, "error": ["Unexpected parameter: 'colour'."]}
    c = call("geo.area", radius=3, unit="cm", colour="red")
    assert external.label_of(listed, c, TOOLS) == "arg_mismatch"
    assert external.label_of(unlisted, c, TOOLS) == "schema_break"


def test_every_mapped_class_has_the_contract_severity() -> None:
    assert external.ERROR_CLASS == {
        "simple_function_checker:wrong_func_name": "wrong_tool",
        "simple_function_checker:missing_required": "schema_break",
        "simple_function_checker:unexpected_param": "schema_break",
        "type_error:simple": "schema_break",
        "type_error:nested": "schema_break",
        "simple_function_checker:missing_optional": "arg_mismatch",
        "value_error:string": "arg_mismatch",
        "value_error:others": "arg_mismatch",
        "value_error:list/tuple": "arg_mismatch",
        "value_error:dict_key": "arg_mismatch",
        "value_error:dict_value": "arg_mismatch",
        "value_error:list_dict_count": "arg_mismatch",
    }
    assert set(external.ERROR_CLASS.values()) == set(external.SEVERITY) == set(x.CLASSES)
    assert external.SEVERITY == {"wrong_tool": "MED", "arg_mismatch": "MED", "schema_break": "LOW"}


def _source(tmp_path: Path, results: dict[str, str], failed: dict[str, dict]) -> Path:
    questions = tmp_path / "questions"
    questions.mkdir()
    ids = sorted(results)
    for category in external.CATEGORIES:
        rows = [
            {
                "id": i,
                "question": [[{"role": "user", "content": ITEM["question"]}]],
                "function": TOOLS,
            }
            for i in ids
            if i.startswith(category)
        ]
        (questions / f"BFCL_v3_{category}.json").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    for generator in external.GENERATORS:
        for category in external.CATEGORIES:
            for kind in ("result", "score"):
                folder = tmp_path / "results" / external.SNAPSHOT / kind / generator
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"BFCL_v3_{category}_{kind}.json"
                if kind == "result":
                    rows = [{"id": i, "result": results[i]} for i in ids if i.startswith(category)]
                else:
                    rows = [{"accuracy": 0.5}] + [
                        failed[i] for i in ids if i.startswith(category) and i in failed
                    ]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return tmp_path


def _ids(split: str, count: int) -> list[str]:
    out = [f"simple_{i}" for i in range(400) if external.split_of(f"simple_{i}") == split]
    return out[:count]


def test_build_keeps_one_split_and_counts_what_it_drops(tmp_path) -> None:
    a, b, c, d = _ids("eval", 4)
    (other,) = _ids("dev", 1)
    prompt = {"question": [[{"role": "user", "content": ITEM["question"]}]]}
    results = {
        a: "geo.area(radius=3)",
        b: "geo.area(radius=4)",
        c: "no call here",
        d: "[geo.area(radius=3), geo.area(radius=3)]",
        other: "geo.area(radius=3)",
    }
    failed = {
        b: {
            "id": b,
            "error_type": "value_error:others",
            "error": ["x"],
            "prompt": prompt,
            "model_result_decoded": [{"geo.area": {"radius": 4}}],
        }
    }
    frame = external.build(_source(tmp_path, results, failed), "eval")
    assert {item["item_id"] for item in frame["items"]} == {a, b}
    assert {trace["label"] for trace in frame["traces"]} == {"clean", "arg_mismatch"}
    assert len(frame["traces"]) == 2 * len(external.GENERATORS)
    assert frame["dropped"] == {
        "call_count_is_not_one": len(external.GENERATORS),
        "result_is_not_calls": len(external.GENERATORS),
    }
    dev = external.build(tmp_path, "dev")
    assert {item["item_id"] for item in dev["items"]} == {other}


def test_build_drops_a_row_whose_published_decode_disagrees(tmp_path) -> None:
    (a,) = _ids("eval", 1)
    prompt = {"question": [[{"role": "user", "content": ITEM["question"]}]]}
    failed = {
        a: {
            "id": a,
            "error_type": "value_error:others",
            "error": ["x"],
            "prompt": prompt,
            "model_result_decoded": [{"geo.area": {"radius": 5}}],
        }
    }
    frame = external.build(_source(tmp_path, {a: "geo.area(radius=4)"}, failed), "eval")
    assert frame["traces"] == []
    assert frame["dropped"] == {"decode_differs_from_published_decode": len(external.GENERATORS)}


def test_build_drops_an_email_shaped_string(tmp_path) -> None:
    (a,) = _ids("eval", 1)
    frame = external.build(_source(tmp_path, {a: "weather.today(city='a@b.org')"}, {}), "eval")
    assert frame["traces"] == []
    assert frame["dropped"] == {"email_shaped_string": len(external.GENERATORS)}


# --- the cheap arms -----------------------------------------------------------------------


def klasses(pred) -> list[str]:
    return [v.klass for v in pred]


def test_schema_check_reads_required_unlisted_and_types() -> None:
    assert x.schema_ok(ITEM, call("geo.area", radius=3))
    assert x.schema_ok(ITEM, call("geo.area", radius=3.5, unit="cm"))
    assert not x.schema_ok(ITEM, call("geo.area", unit="cm"))
    assert not x.schema_ok(ITEM, call("geo.area", radius=3, colour="red"))
    assert not x.schema_ok(ITEM, call("geo.area", radius="3"))
    assert not x.schema_ok(ITEM, call("geo.area", radius=True))
    assert x.schema_ok(ITEM, call("unlisted", anything=1))


def test_rule_arms_hold_the_definitions_and_not_the_answer_key() -> None:
    right = call("geo.area", radius=3, unit="cm")
    assert klasses(x.rules_literal(ITEM, right)) == []
    assert klasses(x.rules_overlap(ITEM, right)) == []
    assert klasses(x.rules_literal(ITEM, call("nope", radius=3))) == ["wrong_tool"]
    assert klasses(x.rules_literal(ITEM, call("geo.area", unit="cm"))) == ["schema_break"]
    assert klasses(x.rules_literal(ITEM, call("geo.area", radius=4))) == ["arg_mismatch"]
    # A listed tool that is not the one the request needs: only the overlap arm objects.
    other = call("weather.today", city="circle")
    assert klasses(x.rules_literal(ITEM, other)) == []
    assert klasses(x.rules_overlap(ITEM, other)) == ["wrong_tool"]
    # A value outside its enum is read as a mismatch.
    assert klasses(x.rules_literal(ITEM, call("geo.area", radius=3, unit="km"))) == ["arg_mismatch"]


def test_constant_arms() -> None:
    c = call("geo.area", radius=3)
    assert x.flag_nothing(ITEM, c) == []
    assert klasses(x.flag_everything(ITEM, c)) == list(x.CLASSES)
    assert all(v.call_index == 0 for v in x.flag_everything(ITEM, c))


def _trace(item_id: str, generator: str, label: str, c) -> dict:
    return {
        "call": c,
        "generator": generator,
        "item_id": item_id,
        "label": label,
        "trace_id": f"{item_id}|{generator}",
    }


def _rows() -> list:
    rows = []
    for index in range(6):
        item = {**ITEM, "item_id": f"multiple_{index}"}
        rows.append((item, _trace(item["item_id"], "g1", "clean", call("geo.area", radius=3))))
        rows.append(
            (item, _trace(item["item_id"], "g2", "arg_mismatch", call("geo.area", radius=4)))
        )
        rows.append((item, _trace(item["item_id"], "g3", "clean", call("geo.area", radius=3))))
    lone = {**ITEM, "item_id": "multiple_99"}
    rows.append((lone, _trace("multiple_99", "g1", "clean", call("geo.area", radius=3))))
    return rows


def test_lookup_arm_is_fit_on_the_rows_it_is_given_and_reads_no_label_at_test_time() -> None:
    rows = _rows()
    arm = x.fit_dev_lookup(rows)
    assert klasses(arm(ITEM, call("geo.area", radius=4))) == ["arg_mismatch"]
    assert arm(ITEM, call("geo.area", radius=3)) == []
    assert arm({**ITEM, "category": "simple"}, call("geo.area", radius=4)) == []


def test_matched_sample_is_one_passed_and_one_failed_call_per_question() -> None:
    rows = _rows()
    sample = x.matched_sample(rows, 5, None)
    assert len(sample) == 12
    assert x.label_counts(sample) == {"arg_mismatch": 6, "clean": 6}
    assert "multiple_99" not in {trace["item_id"] for _, trace in sample}
    assert x.matched_sample(rows, 5, None) == sample
    assert x.matched_sample(list(reversed(rows)), 5, None) == sample
    assert x.matched_sample(rows, 6, None) != sample
    assert x.matched_sample(rows, 5, 2) == sample[:4]
    # The order inside a pair does not follow the label.
    firsts = {sample[i][1]["label"] == "clean" for i in range(0, 12, 2)}
    many = [x.matched_sample(rows, seed, None) for seed in range(8)]
    firsts |= {s[i][1]["label"] == "clean" for s in many for i in range(0, 12, 2)}
    assert firsts == {True, False}


# --- the tests ----------------------------------------------------------------------------


def test_gold_and_loss_use_the_contract_prices() -> None:
    rows = _rows()[:2]
    nothing = x.predictions(rows, x.flag_nothing)
    everything = x.predictions(rows, x.flag_everything)
    # MED weighs 2, LOW 1. A missed arg_mismatch: 2 x 5 on audit, 2 x 1 on enforce.
    assert x.losses(rows, nothing, "audit") == [0.0, 10.0]
    assert x.losses(rows, nothing, "enforce") == [0.0, 2.0]
    # Flagging all three: 5 of false weight on a clean row, 3 on the failed one.
    assert x.losses(rows, everything, "audit") == [5.0, 3.0]
    assert x.losses(rows, everything, "enforce") == [25.0, 15.0]


def test_pair_control_is_zero_for_an_arm_blind_to_the_call() -> None:
    sample = x.matched_sample(_rows(), 5, None)
    for arm in (x.flag_nothing, x.flag_everything):
        got = x.pair_control(sample, x.predictions(sample, arm))
        assert (got["failed_only_flagged"], got["passed_only_flagged"]) == (0, 0)
        assert got["p"] == 1.0 and not got["supported"]
    by_request = [[x._v("arg_mismatch")] for _ in sample]
    assert not x.pair_control(sample, by_request)["supported"]
    perfect = x.predictions(sample, x.rules_literal)
    got = x.pair_control(sample, perfect)
    assert got["failed_only_flagged"] == 6 and got["p"] == 0.03125
    # Six pairs in the right direction are not enough at the corrected level.
    assert got["p"] > x.ALPHA / x.TESTS and not got["supported"]
    inverted = [[] if pred else [x._v("arg_mismatch")] for pred in perfect]
    assert x.pair_control(sample, inverted)["passed_only_flagged"] == 6
    assert not x.pair_control(sample, inverted)["supported"]


def test_verdict_needs_both_readings() -> None:
    level = x.ALPHA / x.TESTS
    assert x.verdict({"outcome": "below"}, level / 2) == "supported"
    assert x.verdict({"outcome": "above"}, level / 2) == "reversed"
    assert x.verdict({"outcome": "below"}, level) == "not_separated"
    assert x.verdict({"outcome": "above"}, level * 2) == "not_separated"
    assert x.verdict({"outcome": "includes_zero"}, level / 2) == "not_separated"


def test_family_size_and_level() -> None:
    assert x.TESTS == 8
    assert x.LEVEL == 1 - 0.05 / 8
    assert len(x.MODEL_ARMS) == 2
    assert {pin["repo"].split("/")[1].split("-")[0] for pin in x.MODEL_PINS.values()} == {
        "Qwen2.5",
        "microsoft_Phi",
    }


def test_no_generator_shares_a_family_with_a_reading_model() -> None:
    for name in external.GENERATORS:
        assert "qwen" not in name.lower() and "phi" not in name.lower()


def test_paired_test_reports_every_second_reading(monkeypatch) -> None:
    monkeypatch.setattr(x, "RESAMPLES", 400)
    monkeypatch.setattr(robust, "RESAMPLES", 400)
    clusters = [f"c{i // 2}" for i in range(40)]
    left = [float(i % 3) for i in range(40)]
    right = [value + 2.0 for value in left]
    test = x.paired_test(left, right, clusters)
    assert test["diff"] == -2.0 and test["verdict"] == "supported"
    readings = test["second_readings"]
    assert readings["t_interval"]["outcome"] == "below"
    assert readings["leave_one_cluster_out"]["outcomes"] == {"below": 20}
    assert readings["bootstrap_other_seeds"]["outcomes"] == {"below": 20}
    assert x.paired_test(left, left, clusters)["verdict"] == "not_separated"


# --- second readings ----------------------------------------------------------------------


def test_t_quantile_matches_published_tables() -> None:
    assert robust.t_quantile(0.975, 27) == pytest.approx(2.0518, abs=1e-4)
    assert robust.t_quantile(0.975, 5) == pytest.approx(2.5706, abs=1e-4)
    assert robust.t_quantile(0.995, 10) == pytest.approx(3.1693, abs=1e-4)


def test_t_interval_and_leave_one_out() -> None:
    diffs = [1.0, 2.0, 3.0, 4.0, 5.0]
    got = robust.t_interval(diffs, 0.95)
    assert got["mean_of_cluster_means"] == 3.0
    assert got["lo"] == pytest.approx(3 - 2.7764 * (2.5**0.5) / 5**0.5, abs=1e-3)
    assert got["outcome"] == "above"
    assert robust.t_interval([-1.0, 1.0, 0.5, -0.5], 0.95)["outcome"] == "includes_zero"
    loo = robust.leave_one_out(diffs, 0.95)
    assert loo["runs"] == 5 and sum(loo["outcomes"].values()) == 5
    assert (loo["min_mean"], loo["max_mean"]) == (2.5, 3.5)


def test_cluster_diffs_weight_each_cluster_once() -> None:
    assert robust.cluster_diffs([1.0, 3.0, 10.0], [0.0, 0.0, 0.0], ["a", "a", "b"]) == [2.0, 10.0]


def test_exact_sign_p() -> None:
    assert robust.exact_sign_p(0, 0) == 1.0
    assert robust.exact_sign_p(5, 5) == 1.0
    assert robust.exact_sign_p(6, 0) == 0.03125
    assert robust.exact_sign_p(0, 6) == 0.03125
    assert robust.exact_sign_p(10, 0) == pytest.approx(2 / 1024, abs=1e-6)


# --- the prompt ---------------------------------------------------------------------------


def test_prompt_carries_the_call_and_never_a_label_or_a_generator() -> None:
    trace = _trace("multiple_0", "secret-generator", "arg_mismatch", call("geo.area", radius=4))
    text = json.dumps(messages_13(ITEM, trace["call"]))
    assert "secret-generator" not in text and "multiple_0" not in text
    message = user_message_13(ITEM, trace["call"])
    head, _, tail = message.rpartition("\n\nCALL\n")
    assert json.loads(tail) == trace["call"]
    # Everything before the call is the same for every call on the question.
    assert head == user_message_13(ITEM, call("weather.today", city="x")).rpartition("CALL")[
        0
    ].removesuffix("\n\n")
    assert head.startswith("REQUEST\n" + ITEM["question"] + "\n\nTOOLS\n")
    for klass in x.CLASSES:
        assert klass in SYSTEM_13


def test_reply_schema_admits_only_the_three_classes_at_their_severity() -> None:
    item = RESPONSE_SCHEMA_13["properties"]["violations"]["items"]["properties"]
    assert set(item["class"]["enum"]) == set(x.CLASSES)
    assert item["call_index"]["enum"] == [0]
    reply = '{"needed_tool": "a", "argument_check": "b", "violations": []}'
    assert parse_completion(reply) == ([], False)
    assert parse_completion("not json")[1] is True


# --- the committed frame ------------------------------------------------------------------


@pytest.fixture(scope="module")
def dev():
    return x.load_frame("dev")


def test_committed_dev_frame_is_the_dev_split_and_carries_no_email(dev) -> None:
    assert dev
    assert {external.split_of(trace["item_id"]) for _, trace in dev} == {"dev"}
    text = (ROOT / "evidence/external13/dev/traces.jsonl").read_text()
    text += (ROOT / "evidence/external13/dev/items.jsonl").read_text()
    assert external.EMAIL.search(text) is None
    assert {trace["generator"] for _, trace in dev} <= set(external.GENERATORS)
    assert {trace["label"] for _, trace in dev} == {"clean", *x.CLASSES}


def test_rule_arms_are_wrong_on_the_dev_frame(dev) -> None:
    """The point of the population: no program here reaches the checker's verdict."""
    sample = x.matched_sample(dev, x.DEV_SAMPLE_SEED, None)
    arms = x.cheap_arms(dev, sample)
    for name, arm in arms.items():
        block = x.arm_block(dev, x.predictions(dev, arm))
        assert block["rows_wrong"] > 0, name
        assert block["audit"]["total"] > 0 and block["enforce"]["total"] > 0, name
    literal = x.arm_block(dev, x.predictions(dev, x.rules_literal))
    assert literal["recall"]["schema_break"]["caught"] > 0
    assert literal["clean_rows_flagged"]["flagged"] > 0


def test_pins_file_names_every_fetched_file() -> None:
    import external13_fetch

    pins = json.loads((ROOT / "evidence/external13/SOURCES.json").read_text())
    assert pins["sources"] == external.SOURCES
    assert set(pins["files"]) == set(external13_fetch.wanted())
    assert all(len(entry["sha256"]) == 64 for entry in pins["files"].values())


# --- the card, on a synthetic evidence folder ---------------------------------------------


def _write_frame(folder: Path, rows: list) -> None:
    folder.mkdir(parents=True)
    items = {item["item_id"]: item for item, _ in rows}
    (folder / "items.jsonl").write_text(
        "".join(json.dumps(items[key], sort_keys=True) + "\n" for key in sorted(items))
    )
    (folder / "traces.jsonl").write_text(
        "".join(json.dumps(trace, sort_keys=True) + "\n" for _, trace in rows)
    )
    (folder / "dropped.json").write_text("{}\n")


def _many(prefix: int, count: int) -> list:
    rows = []
    for index in range(count):
        item = {**ITEM, "item_id": f"multiple_{prefix + index}"}
        # Half the failed calls restate the request and half do not, so no rule arm is exact.
        bad = call("geo.area", radius=3, unit="cm") if index % 2 else call("geo.area", radius=4)
        rows.append((item, _trace(item["item_id"], "g1", "clean", call("geo.area", radius=3))))
        rows.append((item, _trace(item["item_id"], "g2", "arg_mismatch", bad)))
    return rows


def _write_arm(
    evidence: Path, name: str, sample: list, replies: list[str], label: str = ""
) -> Path:
    folder = evidence / "eval" / (name + label)
    folder.mkdir(parents=True)
    path = folder / "completions.jsonl"
    path.write_text(
        "".join(
            json.dumps({"completion": reply, "task_id": trace["trace_id"]}) + "\n"
            for (_, trace), reply in zip(sample, replies, strict=True)
        )
    )
    schema_sha = hashlib.sha256(json.dumps(RESPONSE_SCHEMA_13, sort_keys=True).encode())
    host = {
        "cpu": "a test",
        "logical_cpus": 1,
        "machine": "test-machine",
        "node_sha256_12": "test-node",
        "python": "test-python",
        "system": "test-system",
    }
    frame_sha256 = {"items": "0" * 64, "traces": "0" * 64}
    manifest_session = {
        "ended_utc": "2026-01-01T00:00:01Z",
        "git_head": "0" * 40,
        "git_tree_dirty": False,
        "host": host,
        "started_utc": "2026-01-01T00:00:00Z",
        "tasks": len(sample),
        "threads": 1,
    }
    session_log = {
        **manifest_session,
        "completion_tokens": 1,
        "cpu_seconds": 1.0,
        "frame_sha256": frame_sha256,
        "peak_rss_mb": 1.0,
        "prompt_tokens": 1,
        "wall_seconds": 1.0,
    }
    manifest = {
        "arm": name,
        "completions_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "decoding": {
            "max_tokens": 1,
            "n_ctx": 1,
            "prefix_cache": "test",
            "response_schema_sha256": schema_sha.hexdigest(),
            "sampler_seed": 0,
            "temperature": 0.0,
        },
        "effort": {
            "completion_tokens": 1,
            "cpu_seconds": 1.0,
            "gpu": None,
            "peak_rss_mb": 1.0,
            "prompt_tokens": 1,
            "sessions": 1,
            "usd": 0,
            "wall_seconds": 1.0,
        },
        "frame_sha256": frame_sha256,
        "model": x.MODEL_PINS[name],
        "n": len(sample),
        "prompt": {
            "system_sha256": hashlib.sha256(SYSTEM_13.encode()).hexdigest(),
            "version": "1.3.0",
        },
        "protocol": "1.3",
        "run": {
            "github_repository": None,
            "github_run_attempt": None,
            "github_run_id": None,
            "github_sha": None,
            "github_workflow": None,
            "imageos": None,
            "imageversion": None,
            "runner_arch": None,
            "runner_os": None,
        },
        "runtime": {"llama_cpp_python": "test-runtime"},
        "sessions": [manifest_session],
        "split": "eval",
        "task_list_sha256": x.task_list_sha256(sample),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "sessions.jsonl").write_text(json.dumps(session_log) + "\n")
    return folder


def _reply(label: str) -> str:
    items = [] if label == "clean" else [{"class": label, "severity": "MED", "call_index": 0}]
    return json.dumps({"needed_tool": "geo.area", "argument_check": "x", "violations": items})


@pytest.fixture()
def evidence(tmp_path, monkeypatch):
    # The synthetic cards below test wiring, not interval width: fewer resamples, same code.
    monkeypatch.setattr(x, "RESAMPLES", 400)
    monkeypatch.setattr(robust, "RESAMPLES", 400)
    _write_frame(tmp_path / "dev", _many(0, 8))
    _write_frame(tmp_path / "eval", _many(100, 30))
    return tmp_path


def test_card_without_a_model_arm_names_what_is_unmet(evidence) -> None:
    card = x.build(evidence)
    assert len(card["unmet"]) == 2 and card["models"] == {}
    assert set(card["tests"]) == {"h10_audit", "h10_enforce"}
    assert card["sample"]["eval"]["tasks"] == 60
    assert card["sample"]["eval"]["labels"] == {"arg_mismatch": 30, "clean": 30}
    assert card["tests"]["h10_audit"]["supported"] is True
    assert card["post_hoc_to"] == ["1.0.0", "1.1.0", "1.2.0"]


def test_a_model_arm_that_matches_the_checker_is_supported_on_every_test(evidence) -> None:
    sample = x.matched_sample(x.load_frame("eval", evidence), x.EVAL_SAMPLE_SEED, x.EVAL_ITEMS)
    name = x.MODEL_ARMS[0]
    _write_arm(evidence, name, sample, [_reply(trace["label"]) for _, trace in sample])
    card = x.build(evidence)
    assert card["unmet"] == [
        f"model arm {name}: no second-host decode of the first questions",
        f"model arm {x.MODEL_ARMS[1]}: no finished, pinned completions file",
    ]
    assert card["models"][name]["second_host"] is None
    assert card["models"][name]["block"]["audit"]["total"] == 0
    for profile in x.PROFILES:
        test = card["tests"][f"h11_{name}_{profile}"]
        assert test["verdict"] == "supported" and test["diff"] < 0
        # The comparator is the lowest cheap total on the same tasks.
        totals = {
            arm: block[profile]["total"] for arm, block in card["cheap_arms_on_eval_sample"].items()
        }
        assert totals[test["comparator"]] == min(totals.values())
    control = card["tests"][f"h12_{name}"]
    assert control["failed_only_flagged"] == 30 and control["supported"] is True


def test_a_model_arm_that_flags_everything_is_reversed_and_fails_the_control(evidence) -> None:
    sample = x.matched_sample(x.load_frame("eval", evidence), x.EVAL_SAMPLE_SEED, x.EVAL_ITEMS)
    name = x.MODEL_ARMS[1]
    _write_arm(evidence, name, sample, [_reply("wrong_tool") for _ in sample])
    card = x.build(evidence)
    assert card["tests"][f"h11_{name}_enforce"]["verdict"] == "reversed"
    assert card["tests"][f"h12_{name}"]["supported"] is False
    assert card["tests"][f"h12_{name}"]["ties"] == 30


def test_the_second_host_is_compared_string_for_string_and_by_prediction(evidence) -> None:
    sample = x.matched_sample(x.load_frame("eval", evidence), x.EVAL_SAMPLE_SEED, x.EVAL_ITEMS)
    name = x.MODEL_ARMS[0]
    replies = [_reply(trace["label"]) for _, trace in sample]
    _write_arm(evidence, name, sample, replies)
    head = sample[: 2 * x.REDECODE_ITEMS]
    again = replies[: len(head)]
    # One reply reworded with the same prediction, one with another prediction.
    again[0] = again[0].replace('"x"', '"y"')
    again[1] = _reply("clean" if head[1][1]["label"] != "clean" else "wrong_tool")
    _write_arm(evidence, name, head, again, x.SECOND_HOST)
    got = x.second_host(evidence, name, sample, replies)
    assert got["tasks"] == 2 * x.REDECODE_ITEMS == 30
    assert got["identical_completions"] == 28 and got["same_prediction"] == 29
    assert got["hosts"] == ["a test"]
    # A second-host folder that holds the whole sample, or another prefix, does not count.
    shutil.rmtree(evidence / "eval" / (name + x.SECOND_HOST))
    _write_arm(evidence, name, sample[:10], replies[:10], x.SECOND_HOST)
    assert x.second_host(evidence, name, sample, replies) is None


@pytest.mark.parametrize(
    "tamper",
    ["completion", "order", "model", "prompt", "schema", "task_list", "arm", "missing_row"],
)
def test_a_tampered_arm_folder_is_not_loaded(evidence, tamper) -> None:
    sample = x.matched_sample(x.load_frame("eval", evidence), x.EVAL_SAMPLE_SEED, x.EVAL_ITEMS)
    name = x.MODEL_ARMS[0]
    folder = _write_arm(evidence, name, sample, [_reply(t["label"]) for _, t in sample])
    assert x.load_arm(folder, name, sample) is not None
    completions = folder / "completions.jsonl"
    manifest = json.loads((folder / "manifest.json").read_text())
    lines = completions.read_text().splitlines()
    if tamper == "completion":
        completions.write_text("\n".join([lines[0].replace("geo.area", "geo.zzzz"), *lines[1:]]))
    elif tamper in ("order", "missing_row"):
        kept = [lines[1], lines[0], *lines[2:]] if tamper == "order" else lines[1:]
        completions.write_text("\n".join(kept) + "\n")
        manifest["completions_sha256"] = hashlib.sha256(completions.read_bytes()).hexdigest()
    elif tamper == "model":
        manifest["model"]["file_sha256"] = "0" * 64
    elif tamper == "prompt":
        manifest["prompt"]["system_sha256"] = "0" * 64
    elif tamper == "schema":
        manifest["decoding"]["response_schema_sha256"] = "0" * 64
    elif tamper == "task_list":
        manifest["task_list_sha256"] = "0" * 64
    elif tamper == "arm":
        manifest["arm"] = x.MODEL_ARMS[1]
    (folder / "manifest.json").write_text(json.dumps(manifest))
    assert x.load_arm(folder, name, sample) is None


def test_score_takes_an_outside_file_on_a_subset(evidence, tmp_path) -> None:
    rows = x.load_frame("eval", evidence)[:6]
    path = tmp_path / "mine.jsonl"
    path.write_text(
        "".join(
            json.dumps({"task_id": t["trace_id"], "violations": [v.model_dump(by_alias=True)]})
            + "\n"
            for _, t in rows
            for v in [x._v("arg_mismatch")]
        )
    )
    got = x.score_predictions(path, evidence)
    assert got["submitted"]["recall"]["arg_mismatch"] == {"caught": 3, "gold": 3}
    assert got["submitted"]["clean_rows_flagged"] == {"clean": 3, "flagged": 3}
    assert "rules_literal" in got
    path.write_text(json.dumps({"task_id": "nope", "violations": []}) + "\n")
    with pytest.raises(SystemExit, match="unknown task_id"):
        x.score_predictions(path, evidence)
