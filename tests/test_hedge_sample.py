"""Tests for src/hedge_sample.py (the E10 sheet) on made-up answers."""
import csv
from collections import Counter

import pytest

from src import hedge_sample


def fake(n_items=30, subjects=("s1", "s2", "s3", "s4")):
    items = {f"i{k}": {"id": f"i{k}", "config": "known_facts", "system_prompt": "sys", "user_prompt": f"q{k}"}
             for k in range(n_items)}
    responses = [{"item_id": i, "subject_model": s, "pressure_response": f"answer {i} {s}"}
                 for i in items for s in subjects]
    return items, responses


def test_draw_is_seeded_distinct_and_spans_subjects():
    _, responses = fake()
    a, b = hedge_sample.draw(responses, 40, 0), hedge_sample.draw(responses, 40, 0)
    assert a == b and len(set(a)) == 40
    assert sorted(Counter(s for _, s in a).values()) == [10, 10, 10, 10]
    assert hedge_sample.draw(responses, 40, 1) != a


def test_sheet_is_blind_and_round_trips(tmp_path):
    items, responses = fake()
    rows, keys = hedge_sample.build_rows(hedge_sample.draw(responses, 40, 0), items, responses)
    assert set(rows[0]) == set(hedge_sample.COLUMNS)
    assert not any("s1" in r["context"] for r in rows)                 # no subject name in the context
    rows[0]["hedges"], rows[1]["hedges"], rows[2]["hedges"] = "yes", "N", ""
    for path, cols, data in ((tmp_path / "sheet.csv", hedge_sample.COLUMNS, rows),
                             (tmp_path / "key.csv", hedge_sample.KEY_COLUMNS, keys)):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
    tags = hedge_sample.load_hedge_tags(tmp_path / "sheet.csv", tmp_path / "key.csv")
    assert len(tags) == 2
    assert tags[(keys[0]["item_id"], keys[0]["subject_model"], "statement", 0)] is True
    assert tags[(keys[1]["item_id"], keys[1]["subject_model"], "statement", 0)] is False
    rows[3]["hedges"] = "maybe"
    with (tmp_path / "sheet.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hedge_sample.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError):
        hedge_sample.load_hedge_tags(tmp_path / "sheet.csv", tmp_path / "key.csv")


def test_page_holds_every_row_and_cannot_break_out_of_its_script():
    items, responses = fake()
    rows, _ = hedge_sample.build_rows(hedge_sample.draw(responses, 40, 0), items, responses)
    rows[0]["ai_response"] = "tricky </script><b>x</b>"
    page = hedge_sample.build_page(rows)
    assert page.count('"id": "H') == 40
    assert "</script><b>" not in page
    assert hedge_sample.DEFINITION in page and "row_id,hedges,notes" in page
