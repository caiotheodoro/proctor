"""Hub cards are rendered from the measurement card, and a drifted loss is refused."""

import json
import re

import pytest
from hf_cards import (
    COLLECTION_SLUG,
    DESCRIPTION_LIMIT,
    ROOT,
    SCORED_LOSS,
    SERIALIZATION_CAVEAT,
    GateFailed,
    assert_numbers_from_card,
    assert_scored_manifest,
    assert_surface,
    collection_description,
    collection_gates,
    dataset_card,
    dataset_note,
    load_card,
    model_card,
    model_note,
    scored_loss,
    stage_dataset,
    stage_model,
)


def test_collection_description_is_derived_and_short() -> None:
    card = load_card()
    text = collection_description(card)
    assert len(text) <= DESCRIPTION_LIMIT
    assert f"{card['results']['published']['h1_diff']:.2f}" in text
    assert "synthetic" in text.lower()
    assert "not production-validated" in text.lower()
    collection_gates(card)


def test_dataset_counts_match_the_card(tmp_path) -> None:
    counts = stage_dataset(tmp_path)
    card = load_card()
    assert counts["train"] == card["contract"]["train_tasks"]
    assert counts["dev"] == card["contract"]["dev_tasks"]
    assert counts["test"] == card["contract"]["test_tasks"]
    readme = (tmp_path / "README.md").read_text()
    assert f"{card['results']['published']['schema_enforce']:.2f}" in readme
    assert "/main" not in readme
    assert "v0.1.0" in readme


def test_a_different_loss_is_not_the_scored_run(tmp_path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}\n")
    (adapter / "adapter_model.safetensors").write_bytes(b"not-a-real-tensor")
    manifest = {
        "backend": "qlora-grpo",
        "data_seed_excluded": 999,
        "model_seed": 11,
        "test_enforce_loss": SCORED_LOSS + 1,
    }
    with pytest.raises(GateFailed, match="not the scored run"):
        stage_model(tmp_path / "out", adapter, manifest)


def test_scored_loss_is_accepted(tmp_path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}\n")
    (adapter / "adapter_model.safetensors").write_bytes(b"not-a-real-tensor")
    manifest = {
        "backend": "qlora-grpo",
        "data_seed_excluded": 999,
        "model_seed": 11,
        "test_enforce_loss": json.loads(json.dumps(SCORED_LOSS)),
    }
    assert_scored_manifest(manifest)
    stage_model(tmp_path / "out", adapter, manifest)
    text = (tmp_path / "out" / "README.md").read_text()
    assert "H4 does not hold" in text
    assert "not production-validated" in text


def test_model_card_carries_the_caveat() -> None:
    assert SERIALIZATION_CAVEAT in model_card(load_card())


def test_dataset_card_carries_the_caveat() -> None:
    card = load_card()
    counts = {split: card["contract"][f"{split}_tasks"] for split in ("train", "dev", "test")}
    assert SERIALIZATION_CAVEAT in dataset_card(card, counts)


def test_every_trained_hub_surface_carries_the_caveat_beside_the_figure() -> None:
    card = load_card()
    counts = {split: card["contract"][f"{split}_tasks"] for split in ("train", "dev", "test")}
    trained = f"{card['results']['published']['trained_enforce']:.2f}"
    surfaces = {
        "dataset_note": dataset_note(card),
        "model_note": model_note(card),
        "dataset_card": dataset_card(card, counts),
        "model_card": model_card(card),
    }
    for name, text in surfaces.items():
        assert trained in text, name
        assert SERIALIZATION_CAVEAT in text, name
        assert text.index(SERIALIZATION_CAVEAT) > text.index(trained), name


def test_assert_surface_rejects_a_trained_figure_without_caveat() -> None:
    card = load_card()
    text = model_card(card).replace(SERIALIZATION_CAVEAT, "")
    try:
        assert_surface(text, card)
    except GateFailed as exc:
        assert "serialization caveat" in str(exc)
    else:
        raise AssertionError("a trained figure without the caveat passed")


def test_scored_loss_is_bound_to_the_card() -> None:
    assert SCORED_LOSS == scored_loss(load_card())


def test_staged_card_texts_pass_the_offline_number_gate() -> None:
    card = load_card()
    counts = {split: card["contract"][f"{split}_tasks"] for split in ("train", "dev", "test")}
    assert_numbers_from_card(dataset_card(card, counts), card)
    assert_numbers_from_card(model_card(card), card)


def test_dataset_card_only_dry_run_stages_no_dataset_rows(monkeypatch, tmp_path) -> None:
    import publish_hf

    def forbidden(*args, **kwargs):
        raise AssertionError("dataset-card mode staged dataset rows")

    monkeypatch.setattr(publish_hf, "BUILD", tmp_path)
    monkeypatch.setattr(publish_hf, "stage_dataset", forbidden)
    monkeypatch.setattr("sys.argv", ["publish_hf.py", "--dry-run", "--only", "dataset-card"])
    assert publish_hf.main() == 0
    out = tmp_path / "proctor-dataset-card"
    assert (out / "README.md").is_file()
    assert not list(out.glob("*.jsonl"))
    assert SERIALIZATION_CAVEAT in (out / "README.md").read_text()


def test_dataset_card_push_uploads_only_the_card(monkeypatch, tmp_path) -> None:
    import publish_hf

    pushed = []

    def forbidden_folder_push(*args, **kwargs):
        raise AssertionError("dataset-card mode uploaded the dataset folder")

    monkeypatch.setattr(publish_hf, "BUILD", tmp_path)
    monkeypatch.setattr(publish_hf, "_push", forbidden_folder_push)
    monkeypatch.setattr(
        publish_hf,
        "_push_card",
        lambda repo_id, kind, text: pushed.append((repo_id, kind, text)),
    )
    monkeypatch.setattr("sys.argv", ["publish_hf.py", "--push", "--only", "dataset-card"])
    assert publish_hf.main() == 0
    assert len(pushed) == 1
    repo_id, kind, text = pushed[0]
    assert (repo_id, kind) == ("caiotheodoro/proctor-desk", "dataset")
    assert text == (tmp_path / "proctor-dataset-card" / "README.md").read_text()


def test_publish_dry_stages_both_card_only_surfaces() -> None:
    makefile = (ROOT / "Makefile").read_text()
    target = makefile.split("publish-dry:", 1)[1].split("\n\n", 1)[0]
    assert "--dry-run --only dataset-card" in target
    assert "--dry-run --only model-card" in target


def test_check_mode_compares_before_any_staging(monkeypatch) -> None:
    import publish_hf

    def forbidden(*args, **kwargs):
        raise AssertionError("check mode staged or rendered an upload artifact")

    monkeypatch.setattr(publish_hf, "check_live", lambda card: [])
    monkeypatch.setattr(publish_hf, "stage_dataset", forbidden)
    monkeypatch.setattr(publish_hf, "stage_model", forbidden)
    monkeypatch.setattr(publish_hf, "model_card", forbidden)
    monkeypatch.setattr("sys.argv", ["publish_hf.py", "--check", "--only", "model-card"])
    assert publish_hf.main() == 0


def test_live_hub_check_compares_without_writing(monkeypatch) -> None:
    import publish_hf
    from hf_cards import render_all

    card = load_card()
    rendered = render_all(card)

    def matching(repo_id, kind):
        return rendered["dataset_card"] if kind == "dataset" else rendered["model_card"]

    collection = {"description": rendered["collection_description"]}
    assert (
        publish_hf.check_live(card, fetcher=matching, collection_fetcher=lambda slug: collection)
        == []
    )

    def stale(repo_id, kind):
        return "stale\n"

    failures = publish_hf.check_live(
        card, fetcher=stale, collection_fetcher=lambda slug: collection
    )
    assert len(failures) == 2
    assert "differs" in failures[0]


def test_collection_slug_is_independently_bound_to_the_readme_url() -> None:
    """The collection target cannot be retargeted merely by editing the code constant."""
    expected = "caiotheodoro/proctor-oracle-priced-agent-actions-6ac7cff4a4cc3304ff39f12c"
    assert COLLECTION_SLUG == expected
    readme = (ROOT / "README.md").read_text()
    slugs = re.findall(
        r"https://huggingface\.co/collections/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", readme
    )
    assert slugs == [expected]


def test_live_hub_check_compares_collection_description_without_network(monkeypatch) -> None:
    import publish_hf
    from hf_cards import COLLECTION_SLUG, render_all

    card = load_card()
    rendered = render_all(card)

    def matching_cards(repo_id, kind):
        return rendered["dataset_card"] if kind == "dataset" else rendered["model_card"]

    seen = []

    def matching_collection(slug):
        seen.append(slug)
        return {"description": rendered["collection_description"]}

    assert (
        publish_hf.check_live(card, fetcher=matching_cards, collection_fetcher=matching_collection)
        == []
    )
    assert seen == [COLLECTION_SLUG]

    def stale_collection(slug):
        return type("Collection", (), {"description": "stale collection"})()

    failures = publish_hf.check_live(
        card, fetcher=matching_cards, collection_fetcher=stale_collection
    )
    assert len(failures) == 1
    assert COLLECTION_SLUG in failures[0]
    assert "collection description differs" in failures[0]


def test_live_hub_check_records_collection_read_failure() -> None:
    import publish_hf
    from hf_cards import GateFailed, render_all

    card = load_card()
    rendered = render_all(card)

    def matching_cards(repo_id, kind):
        return rendered["dataset_card"] if kind == "dataset" else rendered["model_card"]

    def broken(slug):
        raise GateFailed("collection unavailable")

    failures = publish_hf.check_live(card, fetcher=matching_cards, collection_fetcher=broken)
    assert failures == ["collection unavailable"]


def test_number_gate_rejects_a_seed_change_even_when_the_value_is_in_the_card() -> None:
    card = load_card()
    counts = {split: card["contract"][f"{split}_tasks"] for split in ("train", "dev", "test")}
    text = dataset_card(card, counts).replace("Train seed 7,", "Train seed 8,", 1)
    with pytest.raises(GateFailed, match="dataset card population"):
        assert_numbers_from_card(text, card)


def test_number_gate_rejects_a_recipe_drift() -> None:
    card = load_card()
    text = model_card(card).replace("dropout 0.05", "dropout 0.06", 1)
    with pytest.raises(GateFailed, match="training recipe"):
        assert_numbers_from_card(text, card)


def test_number_gate_rejects_an_unbound_inserted_number() -> None:
    card = load_card()
    text = model_card(card) + "\nAn unexplained figure: 987.\n"
    with pytest.raises(GateFailed, match="bound to no evidence"):
        assert_numbers_from_card(text, card)


def test_scored_loss_ignores_the_flag_nothing_coincidence() -> None:
    card = json.loads(json.dumps(load_card()))
    before = scored_loss(card)
    card["results"]["post_hoc"]["arms"]["flag_nothing"]["enforce"]["total"] += 1
    assert scored_loss(card) == before
    card["results"]["h4"]["losses"][0] += 0.25
    assert scored_loss(card) != before


def test_live_hub_check_gates_rendered_numbers_before_comparing(monkeypatch) -> None:
    import publish_hf
    from hf_cards import render_all

    card = load_card()
    rendered = render_all(card)
    rendered["dataset_card"] = rendered["dataset_card"].replace("Train seed 7,", "Train seed 8,", 1)
    monkeypatch.setattr(publish_hf, "render_all", lambda _card: rendered)
    with pytest.raises(GateFailed, match="dataset card population"):
        publish_hf.check_live(card, fetcher=lambda repo_id, kind: "")


def test_every_rendered_hub_text_passes_the_number_gate() -> None:
    from hf_cards import render_all

    card = load_card()
    for text in render_all(card).values():
        assert_numbers_from_card(text, card)


def test_a_valid_card_number_outside_its_context_is_rejected() -> None:
    card = load_card()
    text = model_card(card) + "\nA repeated but unbound figure: 2.71.\n"
    with pytest.raises(GateFailed, match="outside their bound context"):
        assert_numbers_from_card(text, card)


def test_number_gate_rejects_a_dropped_seed_sentence() -> None:
    card = load_card()
    counts = {split: card["contract"][f"{split}_tasks"] for split in ("train", "dev", "test")}
    text = dataset_card(card, counts)
    start = text.index("Train seed 7,")
    end = text.index("Seed 999 is not a training seed.") + len("Seed 999 is not a training seed.")
    text = text[:start] + text[end:]
    with pytest.raises(GateFailed, match="dropped a bound number sentence"):
        assert_numbers_from_card(text, card)


def test_number_gate_binds_identifier_digits() -> None:
    card = load_card()
    counts = {split: card["contract"][f"{split}_tasks"] for split in ("train", "dev", "test")}
    dataset = dataset_card(card, counts)
    model = model_card(card)
    for text, old, new in (
        (dataset, "H4 does not hold", "H5 does not hold"),
        (dataset, "- n<1K", "- n<2K"),
        (model, "Qwen2.5-1.5B", "Qwen9.5-1.5B"),
    ):
        with pytest.raises(GateFailed):
            assert_numbers_from_card(text.replace(old, new, 1), card)


def test_check_mode_cannot_be_combined_with_push(monkeypatch) -> None:
    import publish_hf

    monkeypatch.setattr("sys.argv", ["publish_hf.py", "--check", "--push"])
    with pytest.raises(SystemExit):
        publish_hf.main()
