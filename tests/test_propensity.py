"""IPW recovers a constant effect. Propensity scores track scikit-learn."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from statistics_and_eval.causal.propensity import ipw_ate, match_att, propensity_scores


def _draw(n_rows=1600, seed=0):
    rng = np.random.default_rng(seed)
    covariates = rng.normal(size=(n_rows, 2))
    logits = 0.5 * covariates[:, 0] - 0.25 * covariates[:, 1]
    probability = 1.0 / (1.0 + np.exp(-logits))
    treatment = rng.random(n_rows) < probability
    outcome = 1.5 * treatment + covariates[:, 0] + 0.3 * rng.normal(size=n_rows)
    return covariates, treatment, outcome


def test_ipw_recovers_the_treatment_effect():
    covariates, treatment, outcome = _draw()
    scores = propensity_scores(covariates, treatment, seed=0)
    estimate = ipw_ate(outcome, treatment, scores)
    assert abs(estimate - 1.5) < 0.2


def test_propensity_tracks_sklearn_logistic_regression():
    covariates, treatment, outcome = _draw(n_rows=800, seed=1)
    del outcome
    ours = propensity_scores(covariates, treatment, n_iterations=800, seed=0)
    reference = LogisticRegression(max_iter=500).fit(covariates, treatment.astype(int))
    theirs = reference.predict_proba(covariates)[:, 1]
    assert np.corrcoef(ours, theirs)[0, 1] > 0.98


def test_matching_att_is_near_the_constant_effect():
    covariates, treatment, outcome = _draw(n_rows=800, seed=2)
    scores = propensity_scores(covariates, treatment, n_iterations=800, seed=0)
    estimate = match_att(outcome, treatment, scores)
    assert abs(estimate - 1.5) < 0.35
