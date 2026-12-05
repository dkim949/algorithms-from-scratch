"""Polynomial regression from scratch.

Idea
----
Lift each input column to powers 1..degree, then solve an ordinary linear
least-squares problem in that lifted space. Cross terms are not added:
``x1 * x2`` is not a feature. The intercept is the constant column.

Math
----
For one feature and degree 2,

    y_hat = b0 + b1 x + b2 x^2

``b`` is the least-squares solution of the lifted design matrix.
"""

import numpy as np


# 1. Design matrix -----------------------------------------------------------
def _as_2d(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        return X.reshape(-1, 1)
    return X


# 2. Model -------------------------------------------------------------------
class PolynomialRegression:
    """Least squares on per-column polynomial powers."""

    def __init__(self, degree=2):
        if degree < 1:
            raise ValueError("degree must be at least 1.")
        self.degree = degree
        self.coef_ = None

    def _design(self, X):
        X = _as_2d(X)
        columns = [np.ones((len(X), 1))]
        for power in range(1, self.degree + 1):
            columns.append(X**power)
        return np.hstack(columns)

    def fit(self, X, y):
        """Solve the lifted normal equation with a stable least-squares solver."""
        y = np.asarray(y, dtype=float).reshape(-1)
        self.coef_, *_unused = np.linalg.lstsq(self._design(X), y, rcond=None)
        return self

    def predict(self, X):
        if self.coef_ is None:
            raise RuntimeError("Call fit before predict.")
        return self._design(X) @ self.coef_


# 3. Demo --------------------------------------------------------------------
def _demo():
    X = np.linspace(-1, 1, 20)
    y = 1.0 + 2.0 * X - 3.0 * X**2
    model = PolynomialRegression(degree=2).fit(X, y)
    print(model.coef_)


if __name__ == "__main__":
    _demo()
