"""Linear regression by the normal equation.

Idea
----
The same squared-error line as gradient descent, solved in one linear
system. Columns are standardized the same way, so the two modules can be
compared on the original scale.

Math
----
With ``X_b = [1, X_scaled]``,

    theta = (X_b^T X_b)^{-1} X_b^T y

The implementation uses ``numpy.linalg.solve`` on that system. ``solve``
is the normal equation without forming an explicit inverse.
"""

import numpy as np


# 1. Standardization ---------------------------------------------------------
# Same column scaling as linear_regression_gradient_descent.py.
def _as_2d(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        return X.reshape(-1, 1)
    return X


def _as_1d(y):
    return np.asarray(y, dtype=float).reshape(-1)


def _standardize_fit(X):
    mean = np.mean(X, axis=0)
    scale = np.std(X, axis=0)
    return mean, np.where(scale == 0, 1.0, scale)


def _standardize_apply(X, mean, scale):
    return (X - mean) / scale


# 2. Model -------------------------------------------------------------------
class LinearRegressionNormalEquation:
    """Ordinary least squares solved with the normal equation."""

    def __init__(self):
        self.theta = None
        self.mean_ = None
        self.scale_ = None

    def fit(self, X, y):
        """Standardize X and solve X_b^T X_b theta = X_b^T y."""
        X = _as_2d(X)
        y = _as_1d(y)
        self.mean_, self.scale_ = _standardize_fit(X)
        X_scaled = _standardize_apply(X, self.mean_, self.scale_)
        X_b = np.c_[np.ones((X_scaled.shape[0], 1)), X_scaled]
        self.theta = np.linalg.solve(X_b.T @ X_b, X_b.T @ y)
        return self

    def predict(self, X):
        """Predict from features on the original scale."""
        if self.theta is None:
            raise RuntimeError("Call fit before predict.")
        X_scaled = _standardize_apply(_as_2d(X), self.mean_, self.scale_)
        X_b = np.c_[np.ones((X_scaled.shape[0], 1)), X_scaled]
        return X_b @ self.theta

    def get_params(self):
        """Slope and intercept on the original feature scale."""
        if self.theta is None:
            raise RuntimeError("Call fit before get_params.")
        slope = self.theta[1:] / self.scale_
        intercept = self.theta[0] - np.sum(slope * self.mean_)
        return slope, float(intercept)


# 3. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 1)) * 10
    y = 1.5 + 2.0 * X[:, 0]
    model = LinearRegressionNormalEquation()
    model.fit(X, y)
    slope, intercept = model.get_params()
    print(f"slope={slope[0]:.4f} intercept={intercept:.4f}")


if __name__ == "__main__":
    _demo()
