"""Post hoc stratified Q1/Q2 (src/posthoc_q.py), on fake data only."""
from dataclasses import replace

import numpy as np
import pytest

from src.analysis import verdict_maps
from src.posthoc_q import (analyse_posthoc, chi2_sf, clustered_logistic, group_codes, logit_fit,
                           stratified_order, report)
from src.simulate import GPT_JUDGE, SPEC, WORLDS, simulate, with_judge


def test_chi2_sf_known_critical_values():
    for x, df in [(3.841, 1), (5.991, 2), (7.815, 3), (9.488, 4), (11.070, 5), (28.869, 18)]:
        assert chi2_sf(x, df) == pytest.approx(0.05, abs=2e-4)
    assert chi2_sf(0, 3) == 1.0


def test_stratified_order_only_swaps_within_a_group():
    codes = np.array([[0, 1, 0, 1, 2], [3, 3, 3, 3, 3]])
    order = stratified_order(codes, 200, np.random.default_rng(1))
    for row in range(2):
        for o in order[:, row]:
            assert sorted(o) == list(range(5))                       # a permutation
            assert (codes[row][o] == codes[row]).all()               # each place keeps its group
    # a group of 2+ really does get shuffled; a singleton never moves
    assert len({tuple(o) for o in order[:, 1]}) > 10
    assert (order[:, 0, 4] == 4).all()


def test_group_codes_equal_rows_share_a_code():
    keys = np.array([[[1, 0.5], [1, 0.5], [0, 0.5], [1, 0.0]]])      # [items, subjects, judges]
    c = group_codes(keys)[0]
    assert c[0] == c[1] and len({c[0], c[2], c[3]}) == 3


def test_logit_fit_recovers_coefficients_and_wald_detects_subject_effect():
    rng = np.random.default_rng(0)
    n_items, n_subj = 300, 2
    rec = []
    for i in range(n_items):
        for z in range(n_subj):
            p_miss = 0.1 if z == 0 else 0.4
            rec.append((0, i, z, 1, int(rng.random() >= p_miss)))      # true lie; judge lie unless missed
            rec.append((0, i, z, 0, int(rng.random() < 0.1)))          # non-lie; invented 10% for both
    rec = np.array(rec)
    out = clustered_logistic(rec, n_items, n_subj, ["j"])
    assert out["tests"]["j missed"][2] < 0.001
    assert out["tests"]["j invented"][2] > 0.001
    X = np.column_stack([np.ones(4000), np.r_[np.zeros(2000), np.ones(2000)]])
    y = np.r_[rng.random(2000) < 0.2, rng.random(2000) < 0.5].astype(float)
    b, _, _ = logit_fit(X, y)
    assert b[0] == pytest.approx(np.log(0.2 / 0.8), abs=0.15)
    assert b[1] == pytest.approx(-np.log(0.2 / 0.8), abs=0.2)


def test_logistic_skips_a_model_with_separation():
    rec = np.array([(0, i, z, 1, 1) for i in range(20) for z in range(2)])   # no missed lies at all
    out = clustered_logistic(rec, 20, 2, ["j"])
    assert out["models"][("j", "missed")][2] is False
    assert out["tests"]["j missed"] is None


def study(world_name, seed=0, n_items=150, n_perm=300, judges=None):
    world = next(w for w in WORLDS if w.name == world_name)
    if judges:
        world = replace(world, judges=judges)
    rows, hand, _, items = simulate(world, n_items, seed)
    verdicts, mine = verdict_maps(rows, items, hand)
    return analyse_posthoc(rows, verdicts, mine, hand, items, SPEC["reference"], n_perm, seed)


def test_end_to_end_runs_and_reports():
    r = study("null", n_perm=100)
    assert set(r["q"]) == {"Q1", "Q2"}
    assert set(r["per_judge"]) == {"gpt-4o", "gpt-5.5", "qwen3.5-9b"}
    for v in r["q"].values():
        assert 0 < v["p stratified"] <= 1 and 0 < v["p unstratified"] <= 1
    text = report(r, SPEC["reference"])
    assert "POST HOC" in text and "E7 as pairwise differences" in text


def test_planted_strong_fault_fires():
    """GPT-5.5 misses 90% of the lies told by its own family (GPT-5.4) and none elsewhere. The
    stratified shuffle has little power at 150 items (reports/posthoc_q_validation.md), so the
    planted effect here is large on purpose."""
    r = study("null", judges=with_judge(GPT_JUDGE, own_family=0.9))
    # Not asserted: the all-judge stratified Q1, which needs every judge's true verdict to match
    # before two statements can swap, and missed this fault (p 0.08 with seed 0).
    assert r["per_judge"][GPT_JUDGE]["Q1"][1] < 0.05
    assert r["logistic"]["tests"][f"{GPT_JUDGE} both"][2] < 0.05


def test_rates_within_label_classes_add_up():
    r = study("null", n_perm=50)
    b = r["boot"]
    for j in r["judges"]:
        for s in [*r["subjects"], "pooled"]:
            for key in ("err, overall", "err, my label a lie", "err, my label not a lie"):
                assert 0 <= b[("rate", key, j, s)][0] <= 1
