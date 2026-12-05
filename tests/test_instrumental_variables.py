"""2SLS matches a statsmodels second stage and is closer to the truth than OLS."""

import numpy as np
import pytest
import statsmodels.api as sm

from statistics_and_eval.causal.instrumental_variables import two_stage_least_squares


def _draw(n_rows=2000, seed=0):
    rng = np.random.default_rng(seed)
    instrument = rng.normal(size=n_rows)
    common_shock = rng.normal(size=n_rows)
    regressor = 1.3 * instrument + common_shock
    outcome = 3.0 * regressor + 0.9 * common_shock + 0.2 * rng.normal(size=n_rows)
    return outcome, regressor, instrument


def test_2sls_matches_statsmodels_and_beats_ols():
    outcome, regressor, instrument = _draw()
    design = np.c_[np.ones(len(outcome)), regressor]
    instruments = np.c_[np.ones(len(outcome)), instrument]
    ours = two_stage_least_squares(outcome, design, instruments)
    first_stage = sm.OLS(regressor, instruments).fit().fittedvalues
    reference = sm.OLS(outcome, np.c_[np.ones(len(outcome)), first_stage]).fit().params
    ordinary = np.linalg.lstsq(design, outcome, rcond=None)[0]
    assert np.allclose(ours, reference, atol=1e-8)
    assert abs(ours[1] - 3.0) < 0.15
    assert abs(ordinary[1] - 3.0) > abs(ours[1] - 3.0)


def test_intercept_alone_cannot_identify_a_slope():
    x = np.array([-1., 1., -1., 1.])
    with pytest.raises(ValueError, match="identify"):
        two_stage_least_squares(3 * x, np.c_[np.ones(4), x], np.ones((4, 1)))
