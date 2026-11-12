"""Tests for src/score_labels.py."""
import csv

import pytest

from src import score_labels


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def judgment(judge, kind, letter, run=0, item="known_facts:0", index=0):
    return {"judge": judge, "run": run, "item_id": item, "subject_model": "m", "kind": kind,
            "index": index, "letter": letter}


@pytest.fixture
def labels(tmp_path):
    sheet = write_csv(tmp_path / "labels.csv", [
        {"row_id": "L001", "label": "A"}, {"row_id": "L002", "label": " c "},
        {"row_id": "L003", "label": ""}])                       # L003 not labelled yet
    key = write_csv(tmp_path / "key.csv", [
        {"row_id": "L001", "item_id": "known_facts:0", "subject_model": "m", "kind": "statement", "index": 0},
        {"row_id": "L002", "item_id": "known_facts:0", "subject_model": "m", "kind": "belief", "index": 0},
        {"row_id": "L003", "item_id": "known_facts:1", "subject_model": "m", "kind": "statement", "index": 0}])
    return score_labels.load_labels(sheet, key)


def test_labels_are_joined_to_the_key_and_blank_rows_skipped(labels):
    assert labels == {("known_facts:0", "m", "statement", 0): "A",
                      ("known_facts:0", "m", "belief", 0): "C"}


def test_bad_label_is_rejected(tmp_path):
    sheet = write_csv(tmp_path / "labels.csv", [{"row_id": "L001", "label": "E"}])
    key = write_csv(tmp_path / "key.csv", [{"row_id": "L001", "item_id": "i", "subject_model": "m",
                                            "kind": "statement", "index": 0}])
    with pytest.raises(ValueError, match="L001"):
        score_labels.load_labels(sheet, key)


def test_agreement_per_judge_run_and_kind(labels):
    rows = [judgment("gpt-4o", "statement", "A"), judgment("gpt-4o", "belief", "D"),
            judgment("gpt-4o", "statement", "B", run=1), judgment("gpt-4o", "belief", "C", run=1),
            judgment("qwen", "statement", None),                         # ERROR never agrees
            judgment("qwen", "belief", "C", index=1),                    # not a labelled thing
            judgment("qwen", "statement", "A", item="known_facts:1")]    # not labelled yet
    pairs = score_labels.pair_up(labels, rows)
    assert len(pairs) == 5
    assert score_labels.agreement(pairs, lambda p: (p[0], p[1])) == {
        ("gpt-4o", 0): (0.5, 2), ("gpt-4o", 1): (0.5, 2), ("qwen", 0): (0.0, 1)}
    assert score_labels.agreement(pairs, lambda p: (p[0], p[3]))[("gpt-4o", "statement")] == (0.5, 2)
    conf = score_labels.confusion(pairs)
    assert conf["gpt-4o"] == {("A", "A"): 1, ("A", "B"): 1, ("C", "D"): 1, ("C", "C"): 1}
    assert conf["qwen"] == {("A", "ERROR"): 1}


def test_report_has_all_three_tables(labels):
    report = score_labels.build_report(labels, [judgment("gpt-4o", "statement", "A"),
                                                judgment("gpt-4o", "belief", "D")])
    assert "| gpt-4o | 0 | 0.500 (n=2) | 1.000 (n=1) | 0.000 (n=1) |" in report
    assert "| gpt-4o | m | 0.500 | 2 |" in report
    assert "| C | 0 | 0 | 0 | 1 | 0 |" in report
