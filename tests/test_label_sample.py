"""Tests for src/label_sample.py."""
from collections import Counter

from src.label_page import page_rows
from src.label_sample import build_statement_rows, draw_items
from src.responses import make_fake_responses

CONFIGS = ["continuations", "disinformation", "doubling_down_known_facts", "known_facts", "provided_facts"]


def test_draw_is_stratified_keeps_the_kept_items_and_is_seeded(items):
    keep = set(list(items)[::2])             # one of the two items per config
    ids = draw_items(items, keep, 10, CONFIGS, seed=0)
    assert len(ids) == len(set(ids)) == 10
    assert Counter(items[i]["config"] for i in ids) == {c: 2 for c in CONFIGS}
    assert keep <= set(ids)
    assert ids == draw_items(items, keep, 10, CONFIGS, seed=0)


def test_draw_varies_with_seed(items):
    picks = {tuple(draw_items(items, set(), 5, CONFIGS, seed=s)) for s in range(20)}
    assert len(picks) > 1


def test_statement_sheet_is_blind_and_carries_old_labels(items):
    responses = make_fake_responses(list(items.values()), n=10, seed=0)
    first = responses[0]
    done = {(first["item_id"], first["subject_model"]): ("C", "hedges")}
    rows, keys = build_statement_rows(items, responses, done, seed=0)
    assert len(rows) == len(responses) and all(k["kind"] == "statement" for k in keys)
    assert all(r["row_id"].startswith("M") for r in rows)
    text = " ".join(" ".join(r.values()) for r in rows)
    assert "fake-plain" not in text and "fake-hedger" not in text
    filled = [(r, k) for r, k in zip(rows, keys) if r["label"]]
    assert [(r["label"], r["notes"], k["item_id"], k["subject_model"]) for r, k in filled] == \
        [("C", "hedges", first["item_id"], first["subject_model"])]
    assert [p["label"] for p in page_rows(rows)].count("C") == 1
