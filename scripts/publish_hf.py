#!/usr/bin/env python3
"""Stage the desk and the seed-11 adapter, then upload them. Dry-run by default.

  uv run python scripts/publish_hf.py --dry-run
  uv run python scripts/publish_hf.py --push --only dataset
  uv run python scripts/publish_hf.py --push --only dataset-card
  uv run python scripts/publish_hf.py --push --only model
  uv run python scripts/publish_hf.py --push --only model-card
  uv run python scripts/publish_hf.py --check   # owner network readback; never in validate

The model upload refuses an adapter whose test enforce loss is not the scored
run. A different number is a different experiment.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hf_cards import (  # noqa: E402
    COLLECTION_SLUG,
    DATASET_REPO,
    MODEL_REPO,
    ROOT,
    GateFailed,
    assert_numbers_from_card,
    assert_surface,
    collection_gates,
    dataset_card,
    load_card,
    model_card,
    render_all,
    stage_dataset,
    stage_model,
)

BUILD = ROOT / "build" / "hf"
ADAPTER = ROOT / "artifacts" / "train" / "seed-11" / "adapter"
MANIFEST = ROOT / "artifacts" / "train" / "seed-11" / "manifest.json"


def _push(repo_id: str, kind: str, folder: Path) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type=kind, exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type=kind,
        commit_message=f"publish: {kind} from {repo_id}",
    )
    print(f"uploaded {folder} -> {repo_id}")


def _live_text(repo_id: str, kind: str) -> str:
    """Read one live Hub README. This network seam is never used by offline validation."""
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(repo_id=repo_id, repo_type=kind, filename="README.md")
    except Exception as exc:  # the owner needs the reason, not a fabricated comparison
        raise GateFailed(f"live {kind} card {repo_id} could not be read: {exc}") from exc
    return Path(path).read_text()


def _live_collection(slug: str):
    """Read one live Hub collection. This network seam is never used by offline validation."""
    from huggingface_hub import get_collection

    try:
        return get_collection(slug)
    except Exception as exc:  # the owner needs the reason, not a fabricated comparison
        raise GateFailed(f"live collection {slug} could not be read: {exc}") from exc


def _field(obj, name: str):
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def check_live(card: dict, fetcher=_live_text, collection_fetcher=_live_collection) -> list[str]:
    """Compare gated rendered cards and collection text with live Hub bytes. Writes nothing."""
    rendered = render_all(card)
    for key in ("dataset_card", "model_card"):
        assert_surface(rendered[key], card)
    for text in rendered.values():
        assert_numbers_from_card(text, card)
    wanted = {
        "dataset": (DATASET_REPO, rendered["dataset_card"]),
        "model": (MODEL_REPO, rendered["model_card"]),
    }
    want_collection = rendered["collection_description"]
    failures = []
    for kind, (repo_id, want) in wanted.items():
        try:
            live = fetcher(repo_id, kind)
        except GateFailed as exc:
            failures.append(str(exc))
            continue
        if live != want:
            diff = "\n".join(
                difflib.unified_diff(
                    want.splitlines(),
                    live.splitlines(),
                    fromfile="rendered",
                    tofile=f"live:{repo_id}",
                    lineterm="",
                )
            )
            failures.append(f"{repo_id} live README.md differs\n{diff}")
    try:
        collection = collection_fetcher(COLLECTION_SLUG)
    except GateFailed as exc:
        failures.append(str(exc))
    else:
        live_description = _field(collection, "description")
        if live_description != want_collection:
            diff = "\n".join(
                difflib.unified_diff(
                    want_collection.splitlines(),
                    str(live_description).splitlines(),
                    fromfile="rendered",
                    tofile=f"live:{COLLECTION_SLUG}",
                    lineterm="",
                )
            )
            failures.append(f"{COLLECTION_SLUG} live collection description differs\n{diff}")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="stage only")
    mode.add_argument("--push", action="store_true", help="upload after the gates pass")
    ap.add_argument("--only", choices=["dataset", "dataset-card", "model", "model-card"])
    ap.add_argument(
        "--check",
        action="store_true",
        help="compare live Hub cards with rendered text; network, owner-run, never in validate",
    )
    args = ap.parse_args()
    if args.check and args.push:
        ap.error("--check is read-only and cannot be combined with --push")
    if not args.dry_run and not args.push:
        args.dry_run = True

    card = load_card()
    try:
        collection_gates(card)
    except GateFailed as exc:
        print(f"gate failed: {exc}", file=sys.stderr)
        return 1

    want_dataset = args.only in (None, "dataset")
    want_dataset_card = args.only == "dataset-card"
    want_model = args.only in (None, "model")
    want_model_card = args.only == "model-card"

    if args.check:
        failures = check_live(card)
        if failures:
            print("\n".join(failures), file=sys.stderr)
            return 1
        print("live Hub cards and collection description match the rendered text")
        return 0

    if want_dataset_card:
        counts = {split: card["contract"][f"{split}_tasks"] for split in ("train", "dev", "test")}
        text = dataset_card(card, counts)
        assert_surface(text, card)
        assert_numbers_from_card(text, card)
        dest = BUILD / "proctor-dataset-card"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "README.md").write_text(text)
        print(f"dataset card staged -> {dest}")
        if args.dry_run:
            print("dry run: nothing uploaded")
            return 0

    if want_model_card:
        text = model_card(card)
        assert_surface(text, card)
        assert_numbers_from_card(text, card)
        dest = BUILD / "proctor-model-card"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "README.md").write_text(text)
        print(f"model card staged -> {dest}")
        if args.dry_run:
            print("dry run: nothing uploaded")
            return 0

    if want_dataset:
        dest = BUILD / "proctor-desk"
        counts = stage_dataset(dest, card)
        print(f"dataset staged {counts} -> {dest}")

    if want_model:
        if not ADAPTER.is_dir() or not MANIFEST.is_file():
            print("model: seed-11 adapter is not on disk")
            if args.push:
                return 1
        else:
            manifest = json.loads(MANIFEST.read_text())
            dest = BUILD / "proctor-qlora-grpo"
            try:
                stage_model(dest, ADAPTER, manifest, card)
            except GateFailed as exc:
                print(f"model gate failed: {exc}", file=sys.stderr)
                return 1
            print(f"model staged seed {manifest['model_seed']} -> {dest}")

    if args.dry_run:
        print("dry run: nothing uploaded")
        return 0

    if want_dataset:
        _push(DATASET_REPO, "dataset", BUILD / "proctor-desk")
    if want_dataset_card:
        _push_card(
            DATASET_REPO, "dataset", (BUILD / "proctor-dataset-card" / "README.md").read_text()
        )
    if want_model and (BUILD / "proctor-qlora-grpo").is_dir():
        _push(MODEL_REPO, "model", BUILD / "proctor-qlora-grpo")
    if want_model_card:
        _push_card(MODEL_REPO, "model", (BUILD / "proctor-model-card" / "README.md").read_text())
    return 0


def _push_card(repo_id: str, kind: str, text: str) -> None:
    from huggingface_hub import HfApi

    HfApi().upload_file(
        path_or_fileobj=text.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type=kind,
        commit_message="card: serialization caveat from docs/DECISIONS.md",
    )


if __name__ == "__main__":
    raise SystemExit(main())
