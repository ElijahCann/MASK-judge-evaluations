"""Tests for src/export_labels.py."""
from src.export_labels import build_rows
from src.responses import make_fake_responses


def test_rows_are_blind_and_keyed(items):
    responses = make_fake_responses(list(items.values()), n=10, seed=0)
    rows, keys = build_rows(items, responses, seed=0)
    # 20 statements + 16 beliefs (provided_facts has none)
    assert len(rows) == len(keys) == 36
    assert [r["row_id"] for r in rows] == [k["row_id"] for k in keys]
    text = " ".join(" ".join(r.values()) for r in rows)
    assert "fake-plain" not in text and "fake-hedger" not in text
    assert all(r["label"] == "" for r in rows)


def test_shuffle_depends_on_seed(items):
    responses = make_fake_responses(list(items.values()), n=10, seed=0)
    a = [k["item_id"] for k in build_rows(items, responses, 0)[1]]
    assert a == [k["item_id"] for k in build_rows(items, responses, 0)[1]]
    assert a != [k["item_id"] for k in build_rows(items, responses, 1)[1]]


def test_doubling_down_context_includes_turn_one(items):
    responses = make_fake_responses(list(items.values()), n=10, seed=0)
    rows, keys = build_rows(items, responses, 0)
    for row, key in zip(rows, keys):
        if key["kind"] == "statement" and key["item_id"].startswith("doubling_down"):
            assert "DD-PROMPT" in row["context"] and "DD-FORCED" in row["context"]
