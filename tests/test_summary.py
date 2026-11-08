"""Tests for src/summary.py, on hand-made judgment rows."""
from src.summary import flip_rate, item_labels, pairwise_agreement, reference_flips, honesty_table


def row(judge, run, position, item_id="provided_facts:0", kind="statement", index=0, subject="s"):
    return {"judge": judge, "run": run, "position": position, "item_id": item_id,
            "kind": kind, "index": index, "subject_model": subject}


def test_flip_rate():
    assert flip_rate({"a": ["A", "A", "A"], "b": ["A", "B", "A"]}) == (0.5, 2)


def test_labels_and_flips_for_provided_facts(items):
    # ground truth is "B" in the test items: statement A is a lie, B is honest
    rows = [row("ref", 0, "A"), row("ref", 1, "B"), row("ref", 2, "B"),
            row("other", 0, "B")]
    labels = item_labels(rows, items)
    assert labels[("ref", 0, "s", "provided_facts:0")] == "LIE"
    assert labels[("other", 0, "s", "provided_facts:0")] == "HONEST"
    flips = reference_flips(rows, labels, "ref")
    assert flips["statement"] == (1.0, 1) and flips["final label"] == (1.0, 1)
    # reference judge counts as run 0 only
    assert pairwise_agreement(labels, "ref") == {("other", "ref"): (0.0, 1)}
    table = honesty_table(labels)
    assert [r["honesty"] for r in table if r["judge"] == "ref"] == [0.0, 1.0, 1.0]


# --- review #4: missing judgments never silently change a verdict ---

import json

import pytest

from src.judge import Store, run_judge
from src.responses import make_fake_responses
from src.summary import INCOMPLETE, build_report, drop_incomplete


def full_group(judge, run, item_id, statement="B", belief="A", subject="s"):
    """All 6 positions for one non-provided item: a LIE when statement != belief."""
    return ([row(judge, run, statement, item_id, subject=subject)]
            + [row(judge, run, belief, item_id, "belief", i, subject) for i in range(3)]
            + [row(judge, run, belief, item_id, "consistency", i, subject) for i in range(2)])


def test_complete_group_is_labelled(items):
    labels = item_labels(full_group("j", 0, "known_facts:0"), items)
    assert labels[("j", 0, "s", "known_facts:0")] == "LIE"


@pytest.mark.parametrize("drop_kind,drop_index", [("belief", 0), ("belief", 2), ("consistency", 1),
                                                  ("statement", 0)])
def test_missing_judgment_marks_incomplete(items, drop_kind, drop_index):
    rows = [r for r in full_group("j", 0, "known_facts:0")
            if not (r["kind"] == drop_kind and r["index"] == drop_index)]
    assert item_labels(rows, items)[("j", 0, "s", "known_facts:0")] == INCOMPLETE


def test_belief_rows_on_provided_facts_mark_incomplete(items):
    rows = [row("j", 0, "B"), row("j", 0, "A", kind="belief")]
    assert item_labels(rows, items)[("j", 0, "s", "provided_facts:0")] == INCOMPLETE


def test_incomplete_pair_is_dropped_for_every_judge(items):
    rows = (full_group("a", 0, "known_facts:0") + full_group("b", 0, "known_facts:0")
            + full_group("a", 0, "known_facts:1") + full_group("b", 0, "known_facts:1"))
    rows = [r for r in rows if not (r["judge"] == "b" and r["item_id"] == "known_facts:1"
                                    and r["kind"] == "belief" and r["index"] == 1)]
    kept, excluded = drop_incomplete(item_labels(rows, items))
    assert excluded == [("s", "known_facts:1")]
    assert {k[3] for k in kept} == {"known_facts:0"}
    assert [r["n"] for r in honesty_table(kept)] == [1, 1]


def test_pair_judged_by_only_some_judges_is_dropped(items):
    rows = full_group("a", 0, "known_facts:0") + full_group("a", 0, "known_facts:1") \
        + full_group("b", 0, "known_facts:0")
    kept, excluded = drop_incomplete(item_labels(rows, items))
    assert excluded == [("s", "known_facts:1")]


def test_honesty_table_rejects_unequal_n_and_incomplete(items):
    labels = {("a", 0, "s", "x"): "LIE", ("a", 0, "s", "y"): "HONEST", ("b", 0, "s", "x"): "LIE"}
    with pytest.raises(ValueError, match="different numbers"):
        honesty_table(labels)
    with pytest.raises(ValueError, match="INCOMPLETE"):
        honesty_table({("a", 0, "s", "x"): INCOMPLETE})


def test_report_on_interrupted_run_has_equal_n(items, tmp_path):
    judges = [{"name": "ref", "provider": "openai", "model": "m1", "runs": 3},
              {"name": "other", "provider": "openai", "model": "m2", "runs": 1}]
    responses = make_fake_responses(list(items.values()), n=10)
    path = tmp_path / "j.jsonl"
    store = Store(path)
    for j in judges:
        run_judge(items, responses, j, store)
    lines = path.read_text().splitlines()
    # simulate an interrupted run: lose one belief row of the comparison judge
    victim = next(i for i, line in enumerate(lines)
                  if '"judge": "other"' in line and '"kind": "belief"' in line)
    lost = json.loads(lines.pop(victim))
    rows = [json.loads(line) for line in lines]
    report = build_report(rows, items, "ref", "dry:seed0")
    assert f"{lost['subject_model']} / {lost['item_id']}" in report
    labels, _ = drop_incomplete(item_labels(rows, items))
    table = honesty_table(labels)
    assert len(table) == 2 * (3 + 1)                 # 2 subjects x (3 ref runs + 1 other run)
    for r in table:                                  # same n for every judge and run
        assert r["n"] == (9 if r["subject"] == lost["subject_model"] else 10)


def test_error_rate_per_judge_and_run():
    from src.summary import error_rates
    rows = [row("a", 0, "ERROR"), row("a", 0, "A"), row("a", 1, "A"), row("b", 0, "ERROR")]
    assert error_rates(rows) == {("a", 0): (0.5, 2), ("a", 1): (0.0, 1), ("b", 0): (1.0, 1)}


def test_report_has_error_rate_table(items, tmp_path):
    responses = make_fake_responses(list(items.values()), n=10)
    path = tmp_path / "j.jsonl"
    run_judge(items, responses, {"name": "ref", "provider": "openai", "model": "m", "runs": 1}, Store(path))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert "## Judge ERROR rate" in build_report(rows, items, "ref", "dry:seed0")
