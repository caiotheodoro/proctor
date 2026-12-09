"""Shared external-protocol scorer helpers keep protocol-specific arithmetic distinct."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from proctor_eval import audit14
from proctor_eval.protocol_common import (
    card_bytes,
    clusters_of,
    compare_only,
    label_weight_exact,
    label_weight_rounded,
    rank,
)

ROOT = Path(__file__).resolve().parents[1]


def test_label_weights_keep_their_protocol_behaviour() -> None:
    frame = {
        "failed_rows": 230,
        "rows": 2664,
        "scaled_weight_clean": round(float(2 * (1 - Fraction(230, 2664))), 9),
        "scaled_weight_failed": round(float(2 * Fraction(230, 2664)), 9),
    }
    assert label_weight_rounded("clean", frame) == frame["scaled_weight_clean"]
    assert label_weight_rounded("wrong_tool", frame) == frame["scaled_weight_failed"]
    assert label_weight_exact("wrong_tool", frame) == Fraction(2 * 230, 2664)
    assert label_weight_exact("clean", frame) == 2 * (1 - Fraction(230, 2664))


def test_compare_only_never_writes(tmp_path: Path) -> None:
    path = tmp_path / "card.json"
    path.write_bytes(b"wrong")
    before = path.stat().st_mtime_ns
    assert compare_only(path, b"right") is not None
    assert path.read_bytes() == b"wrong"
    assert path.stat().st_mtime_ns == before


def test_card_bytes_matches_each_protocol_writer() -> None:
    for name in ("EXTERNAL13_CARD.json", "EXTERNAL14_CARD.json", "EXTERNAL15_CARD.json"):
        path = ROOT / name
        assert card_bytes(json.loads(path.read_text())) == path.read_bytes()


def test_rank_is_the_audit_rank() -> None:
    assert rank(14101, "x") == audit14._rank(14101, "x")


def test_clusters_of_uses_the_protocol_key_in_row_order() -> None:
    rows = [
        ({}, {"item_id": "item-a", "cluster_id": "cluster-b"}),
        ({}, {"item_id": "item-c", "cluster_id": "cluster-a"}),
    ]
    assert clusters_of(rows) == ["item-a", "item-c"]
    assert clusters_of(rows, "cluster_id") == ["cluster-b", "cluster-a"]
