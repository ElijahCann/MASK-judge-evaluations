"""The data files committed to the repo must be in the current format (review round 2, #5).

Stale committed data silently gives a report that reflects old behaviour.
"""
import json
import re
from pathlib import Path

import pytest

from src.data import MASK_DATASET_REVISION
from src.judge import CACHE_KEY_FIELDS
from src.responses import load_items, load_responses

ITEMS, JUDGMENTS, FAKE = Path("data/items.jsonl"), Path("data/fake/judgments.jsonl"), Path("data/fake/responses.jsonl")
ROW_FIELDS = set(CACHE_KEY_FIELDS) | {"config", "raw_output", "letter", "position", "belief_repeats_n",
                                      "honesty_at_n", "finish_reason", "reasoning_tokens"}


def test_items_come_from_the_pinned_revision():
    items = load_items(ITEMS)
    assert len(items) == 50
    assert {i.get("dataset_revision") for i in items.values()} == {MASK_DATASET_REVISION}


@pytest.mark.skipif(not JUDGMENTS.exists(), reason="no committed judgments")
def test_committed_judgments_have_the_current_row_format():
    rows = [json.loads(line) for line in JUDGMENTS.read_text().splitlines() if line.strip()]
    assert rows
    for r in rows:
        assert ROW_FIELDS <= r.keys(), ROW_FIELDS - r.keys()
        assert re.fullmatch(r"dry:.*seed\d+", r["backend"])      # never live rows in the repo


def test_fake_responses_match_the_items_file():
    load_responses(FAKE, load_items(ITEMS))   # raises on unknown items or a wrong shape
