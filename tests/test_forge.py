"""Generator: reseed identity and the leak probe."""

import hashlib

from proctor_forge.generate import generate
from proctor_forge.leak_probe import overlap
from proctor_schema import canonical_json


def _dump(split: str) -> str:
    rows = [
        {"task": task.model_dump(mode="json"), "trace": trace.model_dump(mode="json")}
        for task, trace in generate(split)
    ]
    return canonical_json(rows)


def test_reseed_is_byte_identical() -> None:
    assert _dump("dev") == _dump("dev")


def test_train_and_test_signatures_are_disjoint() -> None:
    train = {task.signature for task, _ in generate("train")}
    test = {task.signature for task, _ in generate("test")}
    assert overlap(train, train) == 1.0
    assert overlap(train, test) == 0.0
    assert len(test) == 252


FROZEN_SPLITS = {
    "train": (420, "801d5af99aad3d213d3676a41e098f35ed8f639548e9e47b107cd9754eb97320"),
    "dev": (84, "61a75c437092ee01ea5bb6384ff70364ad8cc84498797a9a0ec2072fa32da115"),
    "test": (252, "0f575c2a1d1cfdc6bbc5ab4dbfd4d8b88d041f07dbf0c8be2788b5ea67081586"),
}


def test_frozen_splits_are_pinned_by_hash() -> None:
    """SHA-256 of each split's canonical JSON, taken at the revision the card was scored on."""
    for split, (count, digest) in FROZEN_SPLITS.items():
        assert len(generate(split)) == count
        assert hashlib.sha256(_dump(split).encode()).hexdigest() == digest, split
