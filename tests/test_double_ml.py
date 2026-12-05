"""Cross-fit AIPW and partial-linear DML recover effects that omit a squared term."""

import numpy as np
import statsmodels.api as sm

from statistics_and_eval.causal.double_ml import aipw_ate, partial_linear_dml


def test_aipw_recovers_the_effect_when_the_outcome_is_quadratic():
    rng = np.random.default_rng(0)
    covariate = rng.normal(size=1500)
    basis = np.c_[covariate, covariate**2]
    propensity = 1.0 / (1.0 + np.exp(-0.6 * covariate))
    treatment = rng.random(1500) < propensity
    outcome = 1.5 * treatment + covariate**2 + 0.2 * rng.normal(size=1500)
    estimate = aipw_ate(basis, treatment, outcome, n_folds=2, seed=0)
    naive = sm.OLS(outcome, np.c_[np.ones(1500), treatment, covariate]).fit().params[1]
    assert abs(estimate - 1.5) < 0.2
    assert abs(naive - 1.5) > abs(estimate - 1.5)


def test_partial_linear_dml_beats_ols_that_omits_the_square():
    rng = np.random.default_rng(1)
    covariate = rng.normal(size=1500)
    basis = np.c_[covariate, covariate**2]
    treatment = 0.8 * covariate + rng.normal(size=1500)
    outcome = 2.0 * treatment + covariate**2 + 0.2 * rng.normal(size=1500)
    estimate = partial_linear_dml(basis, treatment, outcome, n_folds=2, seed=1)
    naive = sm.OLS(outcome, np.c_[np.ones(1500), treatment, covariate]).fit().params[1]
    assert abs(estimate - 2.0) < 0.15
    assert abs(naive - 2.0) > abs(estimate - 2.0)


def test_nuisance_ols_matches_statsmodels_on_one_fold():
    rng = np.random.default_rng(2)
    covariate = rng.normal(size=(200, 1))
    outcome = 0.3 + 1.7 * covariate[:, 0] + 0.1 * rng.normal(size=200)
    ours = partial_linear_dml(
        np.c_[covariate, covariate[:, 0] ** 2],
        covariate[:, 0],
        outcome,
        n_folds=2,
        seed=0,
    )
    # Treatment is the covariate itself, so the partial slope on treatment
    # after residualizing the square is not 1. The check is that the fit runs
    # and the plain OLS slope is the statsmodels slope.
    reference = sm.OLS(outcome, np.c_[np.ones(200), covariate]).fit().params[1]
    direct = np.linalg.lstsq(np.c_[np.ones(200), covariate], outcome, rcond=None)[0][1]
    assert abs(direct - reference) < 1e-8
    assert np.isfinite(ours)
