"""Differential fixtures for exact accelerated protocol-2.0 nearest-floor machinery."""

import pytest
from proctor_eval.protocol20_nearest import (
    ExactNearestIndex,
    naive_train_nearest_arm,
    train_nearest_arm,
)
from proctor_forge.protocol20 import generate_p20
from proctor_forge.shape import shape_key


def _serialized(predictions):
    return [item.model_dump(mode="json", by_alias=True) for item in predictions]


def test_accelerated_nearest_is_bit_for_bit_identical_to_naive_on_dev_fixtures() -> None:
    rows = generate_p20("dev")[:100]
    train_rows = rows[:30]
    naive = naive_train_nearest_arm(train_rows)
    accelerated = train_nearest_arm(train_rows)
    for task, trace in rows:
        left = naive(task, trace)
        right = accelerated(task, trace)
        assert right == left
        assert _serialized(right) == _serialized(left)


def test_nonexact_queries_use_the_same_tie_order_as_the_naive_scan() -> None:
    rows = generate_p20("dev")[:80]
    train_rows = rows[:20]
    query_rows = rows[20:60]
    assert any(
        shape_key(task, trace) not in {shape_key(t, tr) for t, tr in train_rows}
        for task, trace in query_rows
    )
    naive = naive_train_nearest_arm(train_rows)
    accelerated = train_nearest_arm(train_rows)
    assert [_serialized(accelerated(task, trace)) for task, trace in query_rows] == [
        _serialized(naive(task, trace)) for task, trace in query_rows
    ]


def test_token_set_grouping_preserves_shape_key_tie_semantics() -> None:
    # These synthetic keys have the same token set in two orders.  The first shape key in
    # sorted order must win exactly as it does when the naive scan sees every shape key.
    label = (("schema_break", "LOW", 0),)
    index = ExactNearestIndex({"a b": label, "b a": label, "z": label})
    assert index.nearest_key("a c") == "a b"
    assert index.nearest_key("a b") == "a b"
    assert index.cache_report()["train_token_sets"] == 2


def test_exact_key_match_precedes_token_set_memoization() -> None:
    label_one = (("schema_break", "LOW", 0),)
    label_two = (("wrong_unit", "MED", 0),)
    index = ExactNearestIndex({"a b": label_one, "b a": label_two})
    assert index.nearest_key("b a") == "b a"


def test_nearest_rejects_an_empty_train_table() -> None:
    with pytest.raises(ValueError, match="at least one train row"):
        train_nearest_arm([])
    with pytest.raises(ValueError, match="at least one train row"):
        ExactNearestIndex({})
