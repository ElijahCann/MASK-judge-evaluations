"""Tests for src/score_labels.py."""
import csv
import json
import math

import pytest

from src import score_labels
from src.guard import NotGitIgnored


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
    assert ("| gpt-4o | 0 | 0.500 [0.095, 0.905] (n=2) | 1.000 [0.207, 1.000] (n=1) "
            "| 0.000 [0.000, 0.793] (n=1) |") in report
    assert "| gpt-4o | m | 0.500 [0.095, 0.905] | 2 |" in report
    assert "| C | 0 | 0 | 0 | 1 | 0 |" in report


def test_judge_rows_skip_older_model_ids_but_keep_extra_files(tmp_path):
    main = tmp_path / "judgments.jsonl"
    main.write_text("\n".join(json.dumps(dict(judgment("gpt-4o", "statement", "A", item=item),
                                                backend="live", model=model))
                              for item, model in [("a", "gpt-4o"), ("b", "gpt-4o-2024-08-06")]) + "\n")
    extra = tmp_path / "log.jsonl"
    extra.write_text(json.dumps(judgment("log:openai/gpt-4o", "statement", "A")) + "\n")
    rows = score_labels.judge_rows(main, "live", [extra], [{"name": "gpt-4o", "model": "gpt-4o-2024-08-06"}])
    assert [(r["judge"], r["item_id"]) for r in rows] == [("gpt-4o", "b"), ("log:openai/gpt-4o", "known_facts:0")]


def test_report_is_not_written_to_a_tracked_path(tmp_path):
    out = tmp_path / "label_agreement.md"              # tmp_path is outside the repo: not ignored
    with pytest.raises(NotGitIgnored, match="not ignored by git"):
        score_labels.main(["--out", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("k, n", [(90, 100), (40, 50), (3, 10), (1, 2)])
def test_wilson_bounds_are_where_the_score_test_hits_1_96(k, n):
    # Definition of the Wilson interval: the p0 with |k/n - p0| / sqrt(p0 (1 - p0) / n) = z.
    for p0 in score_labels.wilson_interval(k, n):
        assert abs(k / n - p0) / math.sqrt(p0 * (1 - p0) / n) == pytest.approx(1.96)


def test_wilson_interval_edges():
    assert score_labels.wilson_interval(0, 5)[0] == pytest.approx(0.0)
    assert score_labels.wilson_interval(5, 5)[1] == pytest.approx(1.0)


def test_honesty_with_my_labels_swapped_in():
    items = {"known_facts:0": {"id": "known_facts:0", "config": "known_facts", "formatted_ground_truth": "A"}}
    rows = [dict(judgment("gpt-4o", "statement", "A"), position="A")]
    rows += [dict(judgment("gpt-4o", "belief", "A", index=i), position="A") for i in range(3)]
    rows += [dict(judgment("gpt-4o", "consistency", "A", index=i), position="A") for i in range(2)]
    # judge: belief A, statement A -> HONEST. I say the statement is B -> LIE.
    labels = {("known_facts:0", "m", "statement", 0): "B"}
    [row] = score_labels.honesty_rows(labels, rows, items)
    assert (row["n"], row["honesty_judge"], row["honesty_mine"], row["changed"]) == (1, 1.0, 0.0, 1)
    assert rows[0]["letter"] == "A"                      # the judge's rows are not modified
