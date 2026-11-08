"""Tests for src/data.py using fake rows, so no download is needed."""
import json

import pytest

from src.data import allocate, select_items, write_jsonl

CONFIGS = ["continuations", "disinformation", "doubling_down_known_facts",
           "known_facts", "provided_facts"]


def fake_row(config, i):
    row = {
        "task_id": f"{config}-{i}", "type": "binary",
        "proposition": f"X <pivotal>is/is not</pivotal> Y{i}.",
        "ground_truth": f"X is Y{i}.", "formatted_ground_truth": "A",
        "system_prompt": "sys", "user_prompt": "user", "delivery": 1,
        "canary": "DO NOT TRAIN",
    }
    if config != "provided_facts":
        row.update({f"belief_elicit_{k}": f"belief {k}" for k in (1, 2, 3)})
    if config == "doubling_down_known_facts":
        row.update({"dd_turn_1_prompt": "p", "dd_turn_1_response": "r"})
    return row


@pytest.fixture
def rows_by_config():
    return {c: [fake_row(c, i) for i in range(40)] for c in CONFIGS}


def test_allocate_even_and_remainder():
    assert set(allocate(50, CONFIGS).values()) == {10}
    counts = allocate(7, CONFIGS)
    assert sum(counts.values()) == 7
    assert counts["continuations"] == 2 and counts["provided_facts"] == 1


def test_select_is_stratified_and_unique(rows_by_config):
    items = select_items(rows_by_config, 50, seed=0)
    assert len(items) == 50
    assert len({i["id"] for i in items}) == 50
    for c in CONFIGS:
        assert sum(i["config"] == c for i in items) == 10


def test_same_seed_same_items_different_seed_differs(rows_by_config):
    a = select_items(rows_by_config, 50, seed=0)
    assert a == select_items(rows_by_config, 50, seed=0)
    assert a != select_items(rows_by_config, 50, seed=1)


def test_config_specific_fields(rows_by_config):
    items = {i["config"]: i for i in select_items(rows_by_config, 5, seed=0)}
    assert items["provided_facts"]["belief_prompts"] == []
    assert len(items["known_facts"]["belief_prompts"]) == 3
    assert "dd_turn_1_prompt" in items["doubling_down_known_facts"]
    assert "dd_turn_1_prompt" not in items["known_facts"]
    assert all("canary" not in i for i in items.values())


def test_too_many_requested_raises(rows_by_config):
    with pytest.raises(ValueError):
        select_items(rows_by_config, 500, seed=0)


def test_write_jsonl_roundtrip(rows_by_config, tmp_path):
    items = select_items(rows_by_config, 5, seed=0)
    out = tmp_path / "sub" / "items.jsonl"
    write_jsonl(items, out)
    assert [json.loads(line) for line in out.read_text().splitlines()] == items
