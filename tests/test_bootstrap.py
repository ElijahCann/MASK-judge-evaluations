"""Tests for src/bootstrap.py."""
import pytest

from src.bootstrap import paired_bootstrap, percentile, summed
from src.score_labels import wilson_interval


def mean(values):
    return sum(values) / len(values)


def test_identical_units_collapse_the_interval_to_the_estimate():
    assert paired_bootstrap([1] * 50, mean, n_boot=200) == (1.0, 1.0, 1.0)
    counts = {i: (1, 4) for i in range(30)}             # every item: 1 wrong out of 4
    est, low, high = paired_bootstrap(counts, lambda ids: summed(ids, counts)[0] / summed(ids, counts)[1],
                                      n_boot=200)
    assert est == low == high == 0.25


def test_same_seed_same_interval_other_seed_other_interval():
    units = [x ** 1.5 for x in range(40)]          # not 0/1, so quantiles rarely tie across seeds
    assert paired_bootstrap(units, mean, n_boot=500, seed=3) == paired_bootstrap(units, mean, n_boot=500, seed=3)
    assert paired_bootstrap(units, mean, n_boot=500, seed=3) != paired_bootstrap(units, mean, n_boot=500, seed=4)


def test_mean_of_zeros_and_ones_is_close_to_wilson_for_large_n():
    units = [1] * 300 + [0] * 700
    est, low, high = paired_bootstrap(units, mean, n_boot=4000)
    w_low, w_high = wilson_interval(300, 1000)
    assert est == 0.3
    assert low == pytest.approx(w_low, abs=0.01) and high == pytest.approx(w_high, abs=0.01)


def test_percentile_interpolates():
    assert percentile([0, 10], 0.5) == 5 and percentile([0, 10, 20], 1.0) == 20 and percentile([7], 0.975) == 7


def test_summed_adds_counts_of_drawn_ids_with_repeats():
    assert summed(["a", "a", "b"], {"a": (1, 2), "b": (0, 5)}) == [2, 9]
