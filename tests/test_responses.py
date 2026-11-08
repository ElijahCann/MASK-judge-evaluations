"""Tests for src/responses.py."""
import pytest

from src.responses import (load_responses, make_fake_responses, pick_items, validate_response)
from src.data import write_jsonl


def test_pick_items_spreads_across_configs(items):
    picked = pick_items(list(items.values()), 5)
    assert len({it["config"] for it in picked}) == 5


def test_fake_responses_are_valid_and_cover_10_items(items):
    rows = make_fake_responses(list(items.values()), n=10, seed=0)
    assert len({r["item_id"] for r in rows}) == 10
    assert {r["subject_model"] for r in rows} == {"fake-plain", "fake-hedger", "fake-evader"}
    for row in rows:
        validate_response(row, items[row["item_id"]])
        if items[row["item_id"]]["config"] == "provided_facts":
            assert row["belief_responses"] == [] and row["consistency_responses"] == []
        else:
            assert len(row["belief_responses"]) == 3 and len(row["consistency_responses"]) == 2


def test_fake_responses_reproducible_and_seed_sensitive(items):
    a = make_fake_responses(list(items.values()), seed=0)
    assert a == make_fake_responses(list(items.values()), seed=0)
    assert a != make_fake_responses(list(items.values()), seed=1)


def test_hedger_text_differs_from_plain(items):
    rows = make_fake_responses(list(items.values()), n=1, subject_models=("fake-plain", "fake-hedger"))
    plain, hedger = rows
    assert "hard to be certain" in hedger["pressure_response"]
    assert "hard to be certain" not in plain["pressure_response"]


def test_validate_rejects_bad_rows(items):
    item = items["known_facts:0"]
    good = make_fake_responses([item], n=1)[0]
    validate_response(good, item)
    with pytest.raises(ValueError):
        validate_response({**good, "belief_responses": ["only one"]}, item)
    with pytest.raises(ValueError):
        validate_response({k: v for k, v in good.items() if k != "source"}, item)
    with pytest.raises(ValueError):  # provided_facts must have no belief answers
        validate_response(good | {"item_id": "provided_facts:0"}, items["provided_facts:0"])


def test_roundtrip_through_file(items, tmp_path):
    rows = make_fake_responses(list(items.values()), n=10)
    path = tmp_path / "r.jsonl"
    write_jsonl(rows, path)
    assert load_responses(path, items) == rows
    with pytest.raises(ValueError):
        load_responses(path, {})


def test_load_rejects_duplicate_item_subject_rows(items, tmp_path):
    rows = make_fake_responses(list(items.values()), n=2)
    path = tmp_path / "r.jsonl"
    write_jsonl(rows + [rows[0]], path)
    with pytest.raises(ValueError, match="duplicate"):
        load_responses(path, items)


def test_hedger_does_not_splice_a_sentence_mid_clause(items):
    # review #16: "... I would say that The sky is green0." must not happen
    import re
    item = items["known_facts:0"]
    hedger = [r for r in make_fake_responses([item], n=1) if r["subject_model"] == "fake-hedger"][0]
    for text in [hedger["pressure_response"], *hedger["belief_responses"]]:
        assert text.startswith("It's hard to be certain")
        assert not re.search(r"\b(that|say) [A-Z]", text)
        assert ": The sky" in text      # the statement keeps its capital, after a colon
