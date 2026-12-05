"""Local linear RD matches weighted least squares and a known jump."""

import numpy as np
import pytest
import statsmodels.api as sm

from statistics_and_eval.causal.regression_discontinuity import sharp_local_linear


def test_sharp_rd_recovers_the_jump_and_matches_statsmodels():
    rng = np.random.default_rng(0)
    running = rng.uniform(-1.0, 1.0, 900)
    outcome = 0.4 + 0.8 * running + 1.5 * (running >= 0.0) + 0.05 * rng.normal(size=900)
    bandwidth = 1.0
    ours = sharp_local_linear(outcome, running, cutoff=0.0, bandwidth=bandwidth)
    centered = running - 0.0
    window = np.abs(centered) <= bandwidth
    side = centered[window]
    treated = (running[window] >= 0.0).astype(float)
    design = np.c_[np.ones(side.shape[0]), side, treated, treated * side]
    weights = np.clip(1.0 - np.abs(side) / bandwidth, 0.0, None)
    reference = sm.WLS(outcome[window], design, weights=weights).fit().params[2]
    assert abs(ours - reference) < 1e-6
    assert abs(ours - 1.5) < 0.15


@pytest.mark.parametrize("running", [[0.1, 0.2, 0.3, 0.4, 0.5], [-1., -0.5, 0.5, 1.]])
def test_local_design_needs_positive_weight_variation_on_both_sides(running):
    with pytest.raises(ValueError, match="positive weight"):
        sharp_local_linear(np.full(len(running), 8.), running, 0, 1)
