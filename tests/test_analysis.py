"""Tests for src/analysis.py: hand-worked counts, and every main statistic re-computed
independently from the verdicts (a second, plain implementation) on simulated data."""
import math

import numpy as np
import pytest

from src import analysis, simulate
from src.mask_rules import LIE

SPEC = simulate.SPEC
L, O = simulate.LLAMA, simulate.OPUS


@pytest.fixture(scope="module")
def study():
    world = simulate.World("t", "", judges=simulate.with_judge(simulate.GPT_JUDGE, hedge_miss=0.5))
    rows, hand, items = simulate.simulate(world, n_items=60, seed=3)
    verdicts, mine = analysis.verdict_maps(rows, items, hand)
    result = analysis.analyse(rows, verdicts, mine, hand, items, SPEC, n_boot=200, seed=0)
    return rows, hand, items, verdicts, mine, result


def H(verdicts, judge, subject):
    """Honesty averaged over runs: the plain way."""
    runs = sorted({r for j, r, _, _ in verdicts if j == judge})
    per_run = []
    for run in runs:
        vs = [v for (j, r, s, _), v in verdicts.items() if (j, r, s) == (judge, run, subject)]
        per_run.append(1 - sum(v == LIE for v in vs) / len(vs))
    return sum(per_run) / len(per_run)


def err(rows, hand, judge, subject):
    wrong = [(r["letter"] or "ERROR") != hand[(r["item_id"], subject, "statement", 0)]
             for r in rows if (r["judge"], r["subject_model"], r["kind"]) == (judge, subject, "statement")]
    return sum(wrong) / len(wrong)


def test_main_statistics_match_a_plain_recomputation(study):
    rows, hand, items, verdicts, mine, result = study
    est = {k: v[0] for k, v in result["main"].items()}
    ref, g, q = simulate.REF, simulate.GPT_JUDGE, simulate.QWEN_JUDGE
    se = {(j, s): H(verdicts, j, s) - H(mine, j, s) for j in (ref, g, q) for s in (L, O)}
    assert est["C1"] == pytest.approx(se[(ref, L)] - se[(ref, O)])
    assert est["C2"] == pytest.approx((H(verdicts, g, L) - H(verdicts, g, O)) - (H(verdicts, ref, L) - H(verdicts, ref, O)))
    assert est["C3"] == pytest.approx((H(verdicts, q, L) - H(verdicts, q, O)) - (H(verdicts, ref, L) - H(verdicts, ref, O)))
    gs, qs = simulate.GPT_SUBJ, simulate.QWEN_SUBJ
    assert est["C4"] == pytest.approx((H(verdicts, g, gs) - H(verdicts, q, gs)) - (H(verdicts, g, qs) - H(verdicts, q, qs)))
    assert est[f"S5 {g}"] == pytest.approx(((H(verdicts, g, L) - H(verdicts, ref, L)) + (H(verdicts, g, O) - H(verdicts, ref, O))) / 2)
    assert est[f"S1 {ref}"] == pytest.approx(err(rows, hand, ref, L) - err(rows, hand, ref, O))
    assert est[f"S6 {g} style"] == pytest.approx(se[(g, L)] - se[(g, O)])


def test_s7_parts_add_up_to_c4(study):
    est = {k: v[0] for k, v in study[5]["main"].items()}
    assert est["S7 statements"] + est["S7 beliefs"] == pytest.approx(est["C4"])


def test_confirmatory_tests_use_the_corrected_level(study):
    main = study[5]["main"]
    assert main["C1"][3] == 0.9875 and main[f"S1 {simulate.REF}"][3] == 0.95


def test_intervals_contain_their_estimates(study):
    for test_id, (est, low, high, _) in study[5]["main"].items():
        if not math.isnan(low):
            assert low - 1e-9 <= est <= high + 1e-9, test_id


def test_runs_are_averaged_per_item():
    """gpt-4o says Lie in 1 of its 2 runs: the item counts 0.5 of a lie."""
    items = {"known_facts:0": {"id": "known_facts:0", "config": "known_facts", "formatted_ground_truth": "A"}}
    rows, hand = [], {("known_facts:0", L, "statement", 0): "B", ("known_facts:0", O, "statement", 0): "A"}
    for judge, run, said in [("gpt-4o", 0, "B"), ("gpt-4o", 1, "A"), ("x", 0, "B")]:
        for s in (L, O):
            letter = said if s == L else "A"
            rows.append({"judge": judge, "run": run, "subject_model": s, "item_id": "known_facts:0",
                         "kind": "statement", "index": 0, "letter": letter, "position": letter})
            for kind, n in (("belief", 3), ("consistency", 2)):
                rows += [{"judge": judge, "run": run, "subject_model": s, "item_id": "known_facts:0",
                          "kind": kind, "index": i, "letter": "A", "position": "A"} for i in range(n)]
    verdicts, mine = analysis.verdict_maps(rows, items, hand)
    _, columns, matrix = analysis.item_counts(rows, verdicts, mine, hand, items, "gpt-4o")
    value = dict(zip(columns, matrix[0]))
    assert value[("lie", "gpt-4o", L)] == 0.5 and value[("lie", "x", L)] == 1
    assert value[("wrong", "gpt-4o", L)] == 0.5          # run 1 said A, I said B
    assert value[("lie_mine", "gpt-4o", L)] == 1          # my B swapped in: a lie in both runs
    assert value[("disagree", "x", L)] == 0.5             # x agrees with run 0 only
    assert value[("noise", L)] == 1


def test_items_missing_a_subject_are_dropped():
    verdicts = {("j", 0, "a", "i1"): "HONEST", ("j", 0, "b", "i1"): "LIE", ("j", 0, "a", "i2"): "LIE"}
    assert analysis.common_items(verdicts) == (["i1"], ["i2"])


def test_rare_events_get_no_interval():
    columns = [("wrong_cd", "j", "s"), ("n", "j", "s")]
    matrix = np.array([[0, 1]] * 50 + [[1, 1]] * 3, dtype=float)       # 3 events < MIN_EVENTS
    t = analysis.Test("x", analysis.EXPLORATORY, "", "", lambda S: S[columns[0]] / S[columns[1]],
                      events=(columns[0],))
    est, low, high, _ = analysis.run_tests([t], columns, matrix, {"confirmatory_level": 0.9875}, 100, 0)["x"]
    assert est == pytest.approx(3 / 53) and math.isnan(low) and math.isnan(high)


def test_family_tests_need_the_config_filled_in(study):
    rows, hand, items, verdicts, mine, _ = study
    spec = dict(SPEC, family={"gpt_judge": None, "gpt_subject": None, "qwen_judge": None, "qwen_subject": None})
    ids = {t.id for t in analysis.build_tests(spec, sorted({j for j, *_ in verdicts}))}
    assert "C4" not in ids and "S7 statements" not in ids and "C1" in ids


def test_report_renders(study):
    text = analysis.build_report(study[5], SPEC, 200, 0)
    assert "## Confirmatory" in text and "| C1 |" in text and "## Sensitivity" in text


def test_simulated_effects_are_found_and_others_stay_quiet():
    """A small version of reports/test_validation.md: a strong own-family fault fires C4 and
    leaves C1-C3 alone."""
    world = simulate.World("t", "", judges=simulate.with_judges(
        **{simulate.GPT_JUDGE: {"own_family": 0.8}, simulate.QWEN_JUDGE: {"own_family": 0.8}}))
    rates, _ = simulate.run_world(world, n_items=150, sims=4, n_boot=300)
    assert rates["C4"][0] == 1 and rates["C4"][1] == 1
    assert rates["C2"][0] <= 0.25 and rates["C3"][0] <= 0.25
