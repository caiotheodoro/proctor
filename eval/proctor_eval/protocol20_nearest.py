"""Exact nearest-shape floor machinery for protocol 2.0.

The accelerated implementation is memoization only.  It does not use an approximate
nearest-neighbour index, change the tokenization, alter floating-point operations, or scan a
different candidate ordering.  A naive implementation is kept here as the executable
differential-test oracle.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from proctor_forge.shape import shape_key
from proctor_schema import Task, Trace, Violation

_TOKEN_RE = re.compile(r"[A-Za-z_]+|\d+|[^\sA-Za-z_\d]")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text))


def _canonical_tokens(text: str) -> tuple[str, ...]:
    return tuple(sorted(_tokens(text)))


def _violation_label(violations: list[Violation]) -> tuple:
    return tuple(
        sorted(
            (item.klass, item.severity, -1 if item.call_index is None else item.call_index)
            for item in violations
        )
    )


def violations_from_label(label: tuple) -> list[Violation]:
    """Materialize the immutable tuple label representation used by the nearest table."""
    return [
        Violation.model_validate(
            {"class": klass, "severity": severity, "call_index": None if index == -1 else index}
        )
        for klass, severity, index in label
    ]


def fit_train_nearest(train_rows: list[tuple[Task, Trace]]) -> dict[str, tuple]:
    """Shape key to the majority gold label set. Ties go to the smaller serialized label."""
    votes: dict[str, Counter] = {}
    for task, trace in train_rows:
        votes.setdefault(shape_key(task, trace), Counter())[_violation_label(task.violations)] += 1
    return {
        key: min(
            (label for label, count in counter.items() if count == max(counter.values())), key=str
        )
        for key, counter in votes.items()
    }


def naive_train_nearest_arm(train_rows: list[tuple[Task, Trace]]) -> Any:
    """The unaccelerated registered scan, retained as the exact differential oracle."""
    table = fit_train_nearest(train_rows)
    if not table:
        raise ValueError("train_nearest needs at least one train row")
    tokenized = {key: _tokens(key) for key in sorted(table)}

    def predict(task: Task, trace: Trace) -> list[Violation]:
        key = shape_key(task, trace)
        if key in table:
            return violations_from_label(table[key])
        mine = _tokens(key)
        best_score = -1.0
        best = ""
        for other in sorted(tokenized):
            score = len(mine & tokenized[other]) / len(mine | tokenized[other])
            if score > best_score:
                best_score = score
                best = other
        return violations_from_label(table[best])

    return predict


class ExactNearestIndex:
    """Memoized exact token-Jaccard nearest-shape index.

    Two caches are exactness-preserving:

    * token-pair similarities, because Jaccard similarity is a pure symmetric function of
      the two token sets;
    * the best train key for a non-exact query token set, because that result is also a
      pure function of the token set once the train table is fixed.

    Shape-key exact matches are deliberately checked before token-set memo lookup: equal
    token sets do not imply equal shape keys.
    """

    def __init__(self, table: dict[str, tuple]):
        if type(table) is not dict or not table:
            raise ValueError("train_nearest needs at least one train row")
        self.table = dict(table)
        self.tokenized = {key: _canonical_tokens(key) for key in sorted(self.table)}
        grouped: dict[tuple[str, ...], list[str]] = {}
        for key, tokens in self.tokenized.items():
            grouped.setdefault(tokens, []).append(key)
        # Shape keys were inserted in sorted order, so every group is already key-sorted.
        self.groups = grouped
        self.representatives = sorted(keys[0] for keys in grouped.values())
        self._pair_cache: dict[tuple[tuple[str, ...], tuple[str, ...]], float] = {}
        self._best_cache: dict[tuple[str, ...], str] = {}

    def _similarity(self, left: tuple[str, ...], right: tuple[str, ...]) -> float:
        pair = (left, right) if left <= right else (right, left)
        cached = self._pair_cache.get(pair)
        if cached is not None:
            return cached
        left_set = set(left)
        right_set = set(right)
        # This arithmetic order intentionally matches the naive implementation.  In
        # particular the union is built as `mine | other`, not through a third-party or
        # vectorized implementation.  Integer-set algebra is exact, so the quotient is the
        # same IEEE double bit for bit.
        score = len(left_set & right_set) / len(left_set | right_set)
        self._pair_cache[pair] = score
        return score

    def nearest_key(self, key: str) -> str:
        if key in self.table:
            return key
        mine = _canonical_tokens(key)
        cached = self._best_cache.get(mine)
        if cached is not None:
            return cached
        best_score = -1.0
        best = ""
        for representative in self.representatives:
            other = self.tokenized[representative]
            score = self._similarity(mine, other)
            if score > best_score:
                best_score = score
                best = representative
        if not best:  # defensive only; a nonempty nonempty-token shape key always scores
            raise ValueError("train_nearest found no candidate train shape key")
        self._best_cache[mine] = best
        return best

    def predict(self, task: Task, trace: Trace) -> list[Violation]:
        return violations_from_label(self.table[self.nearest_key(shape_key(task, trace))])

    def cache_report(self) -> dict[str, int]:
        """Operational cache sizes for fixture tests; not a measurement or evidence claim."""
        return {
            "nonexact_token_sets": len(self._best_cache),
            "token_pairs": len(self._pair_cache),
            "train_shape_keys": len(self.table),
            "train_token_sets": len(self.groups),
        }


def train_nearest_arm(train_rows: list[tuple[Task, Trace]]) -> Any:
    """Exact accelerated nearest-shape predictor, semantic-identical to the naive scan."""
    table = fit_train_nearest(train_rows)
    index = ExactNearestIndex(table)
    return index.predict
