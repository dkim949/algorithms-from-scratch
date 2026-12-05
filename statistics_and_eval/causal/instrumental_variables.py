"""Two-stage least squares.

Idea
----
A regressor that shares a shock with the outcome gives a biased slope.
An instrument moves that regressor and does not otherwise move the outcome.
Two-stage least squares keeps only the part of the regressor that the
instrument can explain, then regresses the outcome on that part.

Math
----
Z holds the instruments and the exogenous columns, including an intercept.
X holds the endogenous regressor and the same exogenous columns.

    X_hat = Z (Z^T Z)^{-1} Z^T X
    beta = (X_hat^T X_hat)^{-1} X_hat^T y

The implementation uses least squares rather than an explicit inverse.
"""

import numpy as np


# 1. Estimator ---------------------------------------------------------------
def _as_2d(values):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        return values.reshape(-1, 1)
    return values


def two_stage_least_squares(outcome, regressors, instruments):
    """Point estimates. ``regressors`` and ``instruments`` include an intercept."""
    outcome = np.asarray(outcome, dtype=float).reshape(-1)
    regressors = _as_2d(regressors)
    instruments = _as_2d(instruments)
    # Step 1: project every regressor onto the instruments.
    fitted, *_ = np.linalg.lstsq(instruments, regressors, rcond=None)
    projected = instruments @ fitted
    # Step 2: regress the outcome on the projected regressors.
    coefficients, _, rank, _ = np.linalg.lstsq(projected, outcome, rcond=None)
    if rank < regressors.shape[1]:
        raise ValueError("The instruments do not identify all regressor coefficients.")
    return coefficients


# 2. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    instrument = rng.normal(size=300)
    shock = rng.normal(size=300)
    regressor = 1.0 * instrument + shock
    outcome = 2.0 * regressor + shock
    design = np.c_[np.ones(300), regressor]
    instruments = np.c_[np.ones(300), instrument]
    print(np.round(two_stage_least_squares(outcome, design, instruments), 3))


if __name__ == "__main__":
    _demo()
