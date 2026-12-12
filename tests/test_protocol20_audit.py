"""Fixture tests for pure protocol-2.0 audit-case and two-reader algebra."""

import json

import pytest
from proctor_eval.protocol20_audit import (
    audit_cases,
    audit_cases_bytes,
    cohens_kappa,
    require_independent_readers,
    select_audit_rows,
    two_reader_analysis,
    validate_reader_labels_text,
    validate_two_reader_analysis,
)
from proctor_forge.protocol20 import generate_p20


def _rows():
    return generate_p20("dev")[:6]


def _cases():
    rows = _rows()
    return audit_cases(rows, [[] for _task, _trace in rows], seed=3101, limit=4)


def _reader_text(case_ids, labels, reader="reader-a", kind="human"):
    rows = [
        {
            "audit_label": label,
            "case_id": case_id,
            "rationale": "fixture rationale",
            "reader": reader,
            "reader_kind": kind,
        }
        for case_id, label in zip(case_ids, labels, strict=True)
    ]
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


def test_audit_cases_are_pure_blinded_and_deterministic(tmp_path) -> None:
    rows = _rows()
    predictions = [[] for _task, _trace in rows]
    cases = audit_cases(rows, predictions, seed=3101, limit=4)
    assert cases == audit_cases(rows, predictions, seed=3101, limit=4)
    assert len(cases) == 4
    encoded = audit_cases_bytes(cases)
    assert audit_cases_bytes(cases) == encoded
    assert b"task_id" not in encoded
    assert all("violations" not in row for row in cases)
    assert all("predicted_violations" in row for row in cases)
    assert list(tmp_path.iterdir()) == []
    selected = select_audit_rows(rows, 3101, 4)
    assert len(selected) == 4
    assert {task.task_id for task, _trace in selected} == {
        task.task_id for task, _trace in select_audit_rows(rows, 3101, 4)
    }


def test_case_selection_rejects_duplicate_task_ids() -> None:
    rows = _rows()[:2]
    duplicate = (rows[0][0], rows[0][1])
    with pytest.raises(ValueError, match="duplicated"):
        select_audit_rows([rows[0], duplicate], seed=1, limit=1)


def test_reader_file_validates_exact_coverage_and_independence() -> None:
    cases = _cases()
    ids = [row["case_id"] for row in cases]
    left = validate_reader_labels_text(
        _reader_text(ids, ["correct", "correct", "incorrect", "unclear"]), cases
    )
    right = validate_reader_labels_text(
        _reader_text(ids, ["correct", "incorrect", "incorrect", "correct"], reader="reader-b"),
        cases,
    )
    left_labels, right_labels, order = require_independent_readers(left, right)
    assert order == sorted(ids)
    assert set(left_labels) == set(right_labels) == set(ids)
    with pytest.raises(ValueError, match="independent"):
        require_independent_readers(left, left)


def test_cohens_kappa_fixture_value() -> None:
    assert cohens_kappa(
        ["correct", "correct", "incorrect"], ["correct", "incorrect", "incorrect"]
    ) == pytest.approx(0.4)
    assert cohens_kappa(["correct", "correct"], ["correct", "correct"]) is None


def test_two_reader_analysis_reports_kappa_disagreement_and_cluster_bootstrap() -> None:
    cases = _cases()
    ids = [row["case_id"] for row in cases]
    left = validate_reader_labels_text(
        _reader_text(ids, ["correct", "correct", "incorrect", "incorrect"]), cases
    )
    right = validate_reader_labels_text(
        _reader_text(ids, ["correct", "incorrect", "incorrect", "correct"], reader="reader-b"),
        cases,
    )
    clusters = {case_id: f"cluster-{index % 2}" for index, case_id in enumerate(ids)}
    got = two_reader_analysis(left, right, clusters, resamples=50, seed=11)
    assert got["agreement"]["agree"] == 2
    assert got["agreement"]["cases"] == 4
    assert got["disagreement"]["cases"] == 2
    assert len(got["disagreement"]["case_ids"]) == 2
    assert got["kappa"]["value"] == pytest.approx(0.0)
    assert 0.0 <= got["agreement"]["bootstrap95"]["lo"] <= 1.0
    assert got == two_reader_analysis(left, right, clusters, resamples=50, seed=11)
    validate_two_reader_analysis(got)


@pytest.mark.parametrize("duplicate_first", (True, False))
def test_reader_duplicate_keys_fail_in_both_byte_orders(duplicate_first) -> None:
    cases = _cases()
    case_id = cases[0]["case_id"]
    if duplicate_first:
        prefix = "{" + json.dumps({"case_id": "foreign-first"})[1:-1] + ","
        middle = f'"audit_label":"correct","case_id":{json.dumps(case_id)},'
    else:
        prefix = "{"
        middle = (
            f'"audit_label":"correct","case_id":{json.dumps(case_id)},"case_id":"foreign-last",'
        )
    tail = '"rationale":"fixture rationale","reader":"reader-a","reader_kind":"human"}'
    text = prefix + middle + tail + "\n"
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        validate_reader_labels_text(text, cases)


def test_reader_file_rejects_foreign_keys_type_confusion_missing_cases_and_agent_rows() -> None:
    cases = _cases()
    ids = [row["case_id"] for row in cases]
    good_rows = [
        {
            "audit_label": "correct",
            "case_id": case_id,
            "rationale": "fixture rationale",
            "reader": "reader-a",
            "reader_kind": "human",
        }
        for case_id in ids
    ]

    def dump(rows):
        return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)

    foreign = [dict(row, foreign=True) for row in good_rows]
    with pytest.raises(ValueError, match="exactly the registered keys"):
        validate_reader_labels_text(dump(foreign), cases)
    confused = [dict(row, rationale=1) for row in good_rows]
    with pytest.raises(ValueError, match="rationale"):
        validate_reader_labels_text(dump(confused), cases)
    with pytest.raises(ValueError, match="exactly once"):
        validate_reader_labels_text(dump(good_rows[:-1]), cases)
    agent = [dict(row, reader_kind="agent") for row in good_rows]
    with pytest.raises(ValueError, match="reader_kind"):
        validate_reader_labels_text(dump(agent), cases)
    bad_label = [dict(row, audit_label="agent-correct") for row in good_rows]
    with pytest.raises(ValueError, match="unregistered audit label"):
        validate_reader_labels_text(dump(bad_label), cases)
    bad_case_type = [dict(row, case_id=[]) for row in good_rows]
    with pytest.raises(ValueError, match="case_id"):
        validate_reader_labels_text(dump(bad_case_type), cases)
    bad_reader_type = [dict(row, reader=1) for row in good_rows]
    with pytest.raises(ValueError, match="provenance"):
        validate_reader_labels_text(dump(bad_reader_type), cases)


def test_two_reader_analysis_rejects_missing_clusters_and_bad_bootstrap_types() -> None:
    cases = _cases()
    ids = [row["case_id"] for row in cases]
    left = validate_reader_labels_text(_reader_text(ids, ["correct"] * 4), cases)
    right = validate_reader_labels_text(
        _reader_text(ids, ["correct"] * 4, reader="reader-b"), cases
    )
    with pytest.raises(ValueError, match="exactly"):
        two_reader_analysis(left, right, {ids[0]: "cluster"}, resamples=10, seed=1)
    with pytest.raises(ValueError, match="resamples"):
        two_reader_analysis(
            left, right, {case_id: "cluster" for case_id in ids}, resamples=True, seed=1
        )


def test_two_reader_analysis_admission_rejects_shallow_or_inconsistent_blocks() -> None:
    import copy

    valid = {
        "agreement": {
            "agree": 1,
            "bootstrap95": {"hi": 1.0, "lo": 0.0, "resamples": 10, "seed": 1},
            "cases": 2,
            "rate": 0.5,
        },
        "confusion_left_then_right": {"correct": {"correct": 1, "incorrect": 1}},
        "disagreement": {"case_ids": ["p20audit-fixture"], "cases": 1, "rate": 0.5},
        "kappa": {
            "bootstrap95": {
                "degenerate_resamples": 0,
                "hi": 0.0,
                "lo": 0.0,
                "resamples": 10,
                "seed": 1,
            },
            "value": 0.0,
        },
        "readers": ["reader-a", "reader-b"],
    }
    validate_two_reader_analysis(valid)

    shallow = {
        "agreement": {"cases": 1},
        "disagreement": {},
        "kappa": {},
        "readers": ["not-a-role", "also-not-a-role"],
    }
    with pytest.raises(ValueError, match="exactly the registered keys"):
        validate_two_reader_analysis(shallow)

    bad_readers = copy.deepcopy(valid)
    bad_readers["readers"] = ["not-a-role", "reader-b"]
    with pytest.raises(ValueError, match="readers"):
        validate_two_reader_analysis(bad_readers)

    bad_rate = copy.deepcopy(valid)
    bad_rate["agreement"]["rate"] = 1.0
    with pytest.raises(ValueError, match="agreement rate"):
        validate_two_reader_analysis(bad_rate)

    bad_disagreement_ids = copy.deepcopy(valid)
    bad_disagreement_ids["disagreement"]["case_ids"] = []
    with pytest.raises(ValueError, match="disagreement ids"):
        validate_two_reader_analysis(bad_disagreement_ids)

    unsorted_ids = copy.deepcopy(valid)
    unsorted_ids["agreement"]["agree"] = 0
    unsorted_ids["agreement"]["rate"] = 0.0
    unsorted_ids["disagreement"]["cases"] = 2
    unsorted_ids["disagreement"]["rate"] = 1.0
    unsorted_ids["disagreement"]["case_ids"] = ["p20audit-z", "p20audit-a"]
    unsorted_ids["confusion_left_then_right"] = {"correct": {"incorrect": 2}}
    with pytest.raises(ValueError, match="disagreement ids"):
        validate_two_reader_analysis(unsorted_ids)

    bad_confusion = copy.deepcopy(valid)
    bad_confusion["confusion_left_then_right"]["correct"]["incorrect"] = 2
    with pytest.raises(ValueError, match="confusion counts"):
        validate_two_reader_analysis(bad_confusion)

    bad_kappa_value = copy.deepcopy(valid)
    bad_kappa_value["kappa"]["value"] = 1.0
    with pytest.raises(ValueError, match="inconsistent with its confusion matrix"):
        validate_two_reader_analysis(bad_kappa_value)

    bad_bootstrap = copy.deepcopy(valid)
    bad_bootstrap["kappa"]["bootstrap95"]["seed"] = 2
    with pytest.raises(ValueError, match="bootstrap metadata"):
        validate_two_reader_analysis(bad_bootstrap)

    bad_kappa_null = copy.deepcopy(valid)
    bad_kappa_null["kappa"]["bootstrap95"]["lo"] = None
    with pytest.raises(ValueError, match="null kappa bootstrap"):
        validate_two_reader_analysis(bad_kappa_null)

    foreign = copy.deepcopy(valid)
    foreign["foreign"] = True
    with pytest.raises(ValueError, match="exactly the registered keys"):
        validate_two_reader_analysis(foreign)
