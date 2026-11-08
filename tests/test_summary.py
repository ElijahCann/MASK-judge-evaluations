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
