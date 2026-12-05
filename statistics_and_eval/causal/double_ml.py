"""Cross-fit AIPW and a partially linear double ML slope.

Idea
----
Nuisance models (the propensity, and the outcome given covariates) are fit
on other folds. The treatment contrast on a fold uses those out-of-fold
predictions. That is cross-fitting.

Math
----
AIPW score, with e(x) = P(D=1 | X) and mu_d(x) = E[Y | D=d, X]:

    psi = mu_1 - mu_0 + D (Y - mu_1) / e - (1 - D) (Y - mu_0) / (1 - e)

The ATE is the mean of psi.

Partially linear model Y = theta D + g(X) + error, D = m(X) + error.
Cross-fitted residuals D_res and Y_res give

    theta = (D_res · Y_res) / (D_res · D_res)
"""

import numpy as np

from supervised.linear_models.logistic_regression import LogisticRegression


# 1. Nuisance regressions ----------------------------------------------------
def _with_intercept(covariates):
    covariates = np.asarray(covariates, dtype=float)
    if covariates.ndim == 1:
        covariates = covariates.reshape(-1, 1)
    return np.c_[np.ones((len(covariates), 1)), covariates]


def _ols_predict(train_x, train_y, test_x):
    design = _with_intercept(train_x)
    coefficients, *_ = np.linalg.lstsq(design, np.asarray(train_y, dtype=float), rcond=None)
    return _with_intercept(test_x) @ coefficients


def _propensity_predict(train_x, train_d, test_x, seed):
    model = LogisticRegression(learning_rate=0.8, n_iterations=500, seed=seed)
    model.fit(train_x, np.asarray(train_d, dtype=float))
    return np.clip(model.predict_proba(test_x), 0.01, 0.99)


def _folds(n_rows, n_folds, seed):
    if not 2 <= n_folds <= n_rows:
        raise ValueError("Cross-fitting needs between 2 and n_rows folds.")
    order = np.random.default_rng(seed).permutation(n_rows)
    return np.array_split(order, n_folds)


# 2. AIPW --------------------------------------------------------------------
def aipw_ate(covariates, treatment, outcome, n_folds=2, seed=0):
    """Cross-fit AIPW average treatment effect. Treatment is 0/1."""
    covariates = np.asarray(covariates, dtype=float)
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    outcome = np.asarray(outcome, dtype=float).reshape(-1)
    if not np.all(np.isin(treatment, [0, 1])):
        raise ValueError("AIPW treatment must be binary.")
    scores = np.zeros(len(outcome))
    for fold, test_index in enumerate(_folds(len(outcome), n_folds, seed)):
        train_index = np.setdiff1d(np.arange(len(outcome)), test_index, assume_unique=False)
        treated = treatment[train_index] == 1
        control = ~treated
        if not (treated.any() and control.any()):
            raise ValueError("Each training fold needs both treatment arms.")
        propensity = _propensity_predict(
            covariates[train_index], treatment[train_index], covariates[test_index], seed + fold
        )
        mu1 = _ols_predict(
            covariates[train_index][treated], outcome[train_index][treated], covariates[test_index]
        )
        mu0 = _ols_predict(
            covariates[train_index][control], outcome[train_index][control], covariates[test_index]
        )
        d_test = treatment[test_index]
        y_test = outcome[test_index]
        scores[test_index] = (
            mu1
            - mu0
            + d_test * (y_test - mu1) / propensity
            - (1.0 - d_test) * (y_test - mu0) / (1.0 - propensity)
        )
    return float(np.mean(scores))


# 3. Partially linear DML ----------------------------------------------------
def partial_linear_dml(covariates, treatment, outcome, n_folds=2, seed=0):
    """Cross-fit residual-on-residual slope. Treatment may be continuous."""
    covariates = np.asarray(covariates, dtype=float)
    treatment = np.asarray(treatment, dtype=float).reshape(-1)
    outcome = np.asarray(outcome, dtype=float).reshape(-1)
    treatment_residual = np.zeros(len(outcome))
    outcome_residual = np.zeros(len(outcome))
    for fold, test_index in enumerate(_folds(len(outcome), n_folds, seed)):
        train_index = np.setdiff1d(np.arange(len(outcome)), test_index, assume_unique=False)
        treatment_hat = _ols_predict(
            covariates[train_index], treatment[train_index], covariates[test_index]
        )
        outcome_hat = _ols_predict(
            covariates[train_index], outcome[train_index], covariates[test_index]
        )
        treatment_residual[test_index] = treatment[test_index] - treatment_hat
        outcome_residual[test_index] = outcome[test_index] - outcome_hat
    denominator = float(np.dot(treatment_residual, treatment_residual))
    tolerance = np.finfo(float).eps * max(covariates.shape) * np.linalg.norm(treatment)
    if np.linalg.norm(treatment_residual) <= tolerance:
        raise ValueError("Treatment residual has no variation.")
    return float(np.dot(treatment_residual, outcome_residual) / denominator)


# 4. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    covariate = rng.normal(size=600)
    basis = np.c_[covariate, covariate**2]
    treatment = rng.random(600) < 0.5
    outcome = 1.5 * treatment + covariate**2
    print(round(aipw_ate(basis, treatment, outcome, n_folds=2, seed=0), 3))


if __name__ == "__main__":
    _demo()
