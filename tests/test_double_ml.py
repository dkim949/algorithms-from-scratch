"""Cross-fit AIPW and partial-linear DML recover effects that omit a squared term."""

import numpy as np
import pytest
import statsmodels.api as sm

from statistics_and_eval.causal.double_ml import aipw_ate, partial_linear_dml


def test_aipw_recovers_the_effect_when_the_outcome_is_quadratic():
    rng = np.random.default_rng(0)
    covariate = rng.normal(size=1500)
    basis = np.c_[covariate, covariate**2]
    propensity = 1.0 / (1.0 + np.exp(-0.45 * (covariate**2 - 1)))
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
    treatment = 0.8 * covariate + covariate**2 + rng.normal(size=1500)
    outcome = 2.0 * treatment + covariate**2 + 0.2 * rng.normal(size=1500)
    estimate = partial_linear_dml(basis, treatment, outcome, n_folds=2, seed=1)
    naive = sm.OLS(outcome, np.c_[np.ones(1500), treatment, covariate]).fit().params[1]
    assert abs(estimate - 2.0) < 0.15
    assert naive > 2.3


def test_dml_rejects_treatment_explained_by_the_controls():
    rng = np.random.default_rng(2)
    x = rng.normal(size=200)
    y = 0.3 + 1.7 * x + 0.1 * rng.normal(size=200)
    with pytest.raises(ValueError, match="no variation"):
        partial_linear_dml(np.c_[x, x**2], x, y)


@pytest.mark.parametrize("treatment", [np.ones(8), np.array([0] + [1] * 7)])
def test_aipw_requires_both_arms_in_each_training_fold(treatment):
    with pytest.raises(ValueError, match="both treatment arms"):
        aipw_ate(np.arange(8)[:, None], treatment, np.full(8, 8.0))
