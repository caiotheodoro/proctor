"""Leak probe.

Default mode prints 1.0 for a protocol-1.0 split with itself and 0.0 for train against
test. `--population 2.0` compares protocol-2.0 structural keys without building eval rows.
"""

from __future__ import annotations

import argparse

from proctor_forge.generate import generate


def overlap(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", default="1.0", choices=("1.0", "2.0"))
    args = parser.parse_args()
    if args.population == "2.0":
        from proctor_forge.protocol20 import keys_by_split

        keys = keys_by_split()
        train, dev, eval_keys = (set(keys[name]) for name in ("train", "dev", "eval"))
        values = (
            overlap(train, dev),
            overlap(train, eval_keys),
            overlap(dev, eval_keys),
        )
        print(" ".join(f"{value:.1f}" for value in values))
        if values != (0.0, 0.0, 0.0):
            raise SystemExit(1)
        return
    train = {task.signature for task, _ in generate("train")}
    test = {task.signature for task, _ in generate("test")}
    same = overlap(train, train)
    cross = overlap(train, test)
    print(f"{same:.1f} {cross:.1f}")
    if same != 1.0 or cross != 0.0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
