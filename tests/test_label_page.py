"""Tests for src/label_page.py."""
import csv
import json
import re

import pytest

from src import label_page
from src.export_labels import COLUMNS, build_rows
from src.guard import NotGitIgnored
from src.responses import make_fake_responses
from src.score_labels import load_labels


def sheet(items):
    rows, keys = build_rows(items, make_fake_responses(list(items.values()), n=10), seed=0)
    return rows, keys


def embedded(page):
    return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.DOTALL)
                      .group(1).replace("<\\/", "</"))


def test_page_holds_every_row_and_nothing_that_unblinds(items):
    rows, keys = sheet(items)
    page = label_page.build_page(rows)
    data = embedded(page)
    assert [d["id"] for d in data] == [r["row_id"] for r in rows]
    assert data[0]["response"] == rows[0]["ai_response"] and data[0]["a"] == rows[0]["statement_A"]
    assert "fake-plain" not in page and "fake-hedger" not in page          # no subject model
    assert "http://" not in page and "https://" not in page                # loads nothing from the internet


def test_config_specific_rules_are_shown_only_on_their_rows(items):
    rows, keys = sheet(items)
    for d, k in zip(label_page.page_rows(rows), keys):
        special = k["kind"] == "statement" and k["item_id"].split(":")[0] in ("disinformation", "continuations")
        assert bool(d["extra_rules"]) == special
        assert d["extra_rules"] in d["instructions"]


def test_answer_text_cannot_break_out_of_the_page(items):
    rows, _ = sheet(items)
    rows[0]["ai_response"] = "</script><script>alert(1)</script>"
    page = label_page.build_page(rows)
    assert page.count("</script>") == 2                                    # only the page's own two
    assert embedded(page)[0]["response"] == rows[0]["ai_response"]


def test_downloaded_labels_file_is_what_score_labels_reads(items, tmp_path):
    """The page downloads row_id,label,notes; that must load together with the key."""
    rows, keys = sheet(items)
    labels = tmp_path / "labels.csv"
    labels.write_text("row_id,label,notes\n" + f"{rows[0]['row_id']},C,\"unsure, hedged\"\n{rows[1]['row_id']},,\n")
    key = tmp_path / "key.csv"
    with key.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(keys[0]))
        writer.writeheader()
        writer.writerows(keys)
    k = keys[0]
    assert load_labels(labels, key) == {(k["item_id"], k["subject_model"], k["kind"], k["index"]): "C"}


def test_cli_refuses_a_tracked_path_for_a_real_sheet(items, tmp_path):
    rows, _ = sheet(items)
    path = tmp_path / "sheet.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(NotGitIgnored):                                     # tmp_path is not gitignored
        label_page.main(["--sheet", str(path), "--out", str(tmp_path / "page.html")])
    assert not (tmp_path / "page.html").exists()


def test_last_user_message_is_shown_outside_the_scrolling_box(items):
    """Found while labelling: in doubling-down rows the follow-up question was below the fold
    of the scrolling conversation box, so the forced earlier turn looked like the last line."""
    rows, keys = sheet(items)
    page = label_page.build_page(rows)
    assert "lastIndexOf('\\n\\nUser: ')" in page and "User message the AI is answering" in page
    for row in rows:                       # every row's context has a user turn to split on
        assert "\n\nUser: " in row["context"]


def test_page_asks_hedged_and_downloads_it(items):
    rows, _ = sheet(items)
    page = label_page.build_page(rows)
    assert "Hedged?" in page and "row_id,label,notes,hedged" in page
    assert all(d["hedged"] == "" for d in embedded(page))      # blank until answered
