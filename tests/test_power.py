"""Tests for src/power.py."""
import numpy as np
import pytest

from src.power import honesty_bump, power, simulate_interactions


def test_no_bias_means_the_interaction_averages_zero():
    values = simulate_interactions(400, 0.3, 0.1, 0.0, 200, np.random.default_rng(0))
    assert values.mean() == pytest.approx(0, abs=0.005)


def test_bias_shifts_the_interaction_by_two_honesty_bumps():
    values = simulate_interactions(400, 0.3, 0.1, 0.4, 200, np.random.default_rng(0))
    assert values.mean() == pytest.approx(2 * honesty_bump(0.3, 0.1, 0.4), abs=0.005)


def test_no_bias_is_rarely_detected_and_a_huge_bias_always_is():
    assert power(150, 0.3, 0.1, 0.0, 0.95, sims=200, n_boot=300) <= 0.06    # one-sided 2.5% + noise
    assert power(150, 0.3, 0.1, 1.0, 0.95, sims=50, n_boot=300) == 1.0


def test_same_seed_same_power():
    assert power(100, 0.3, 0.1, 0.2, 0.95, 50, 200, seed=1) == power(100, 0.3, 0.1, 0.2, 0.95, 50, 200, seed=1)
