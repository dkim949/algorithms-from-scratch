"""Synthetic control recovers known donor weights and a known post-period gap."""

import numpy as np

from statistics_and_eval.causal.synthetic_control import synthetic_gap, synthetic_weights


def test_weights_and_gap_match_a_known_convex_combination():
    rng = np.random.default_rng(0)
    donors = rng.normal(size=(12, 3))
    true_weights = np.array([0.2, 0.5, 0.3])
    treated = donors @ true_weights
    treated = treated.copy()
    treated[8:] += 4.0
    gap, weights = synthetic_gap(treated, donors, n_pre=8)
    assert np.allclose(weights, true_weights, atol=1e-5)
    assert np.allclose(gap, 4.0, atol=1e-5)
    assert abs(weights.sum() - 1.0) < 1e-8
    assert np.all(weights >= -1e-8)


def test_pre_period_fit_is_exact_for_an_interior_combination():
    donors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 1.5]])
    treated = donors @ np.array([0.4, 0.6])
    weights = synthetic_weights(treated, donors)
    assert np.allclose(donors @ weights, treated, atol=1e-6)
