"""Propensity score weighting and nearest-neighbor matching.

Idea
----
Model the probability of treatment from covariates. Inverse probability
weights rebuild the treated and untreated means as if treatment had been
assigned at random given those covariates. Matching pairs each treated row
with the untreated row whose propensity is closest.

Math
----
e(x) = P(D = 1 | X = x), fit by logistic regression.

Hajek inverse-probability weights:

    w1 = D / e(X),  w0 = (1 - D) / (1 - e(X))
    ATE = sum(w1 Y) / sum(w1) - sum(w0 Y) / sum(w0)

Probabilities are clipped to [0.01, 0.99] so one row cannot dominate.
"""

import numpy as np

from supervised.linear_models.logistic_regression import LogisticRegression


# 1. Propensity --------------------------------------------------------------
def propensity_scores(covariates, treatment, learning_rate=0.8, n_iterations=600, seed=0):
    """Return P(D=1 | X), clipped away from 0 and 1."""
    model = LogisticRegression(
        learning_rate=learning_rate, n_iterations=n_iterations, seed=seed
    )
    model.fit(covariates, np.asarray(treatment, dtype=float))
    scores = model.predict_proba(covariates)
    return np.clip(scores, 0.01, 0.99)


# 2. Inverse probability weights --------------------------------------------
def ipw_ate(outcome, treatment, scores):
    """Hajek ATE from outcome, treatment, and propensity scores."""
    outcome = np.asarray(outcome, dtype=float).reshape(-1)
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    treated_weight = treatment / scores
    control_weight = (1.0 - treatment) / (1.0 - scores)
    treated_mean = np.sum(treated_weight * outcome) / np.sum(treated_weight)
    control_mean = np.sum(control_weight * outcome) / np.sum(control_weight)
    return float(treated_mean - control_mean)


# 3. Matching ----------------------------------------------------------------
def match_att(outcome, treatment, scores):
    """1:1 nearest-neighbor ATT on the propensity score, with replacement."""
    outcome = np.asarray(outcome, dtype=float).reshape(-1)
    treatment = np.asarray(treatment, dtype=bool).reshape(-1)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    treated = np.flatnonzero(treatment)
    control = np.flatnonzero(~treatment)
    if len(treated) == 0 or len(control) == 0:
        raise ValueError("Matching needs both treated and untreated rows.")
    gaps = []
    for index in treated:
        distance = np.abs(scores[control] - scores[index])
        neighbor = control[int(np.argmin(distance))]
        gaps.append(outcome[index] - outcome[neighbor])
    return float(np.mean(gaps))


# 4. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    covariates = rng.normal(size=(400, 1))
    scores = 1.0 / (1.0 + np.exp(-covariates[:, 0]))
    treatment = rng.random(400) < scores
    outcome = 2.0 * treatment + covariates[:, 0]
    fitted = propensity_scores(covariates, treatment, seed=0)
    print("IPW", round(ipw_ate(outcome, treatment, fitted), 3))


if __name__ == "__main__":
    _demo()
