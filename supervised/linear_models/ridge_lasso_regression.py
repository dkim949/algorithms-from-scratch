"""Ridge and lasso regression from scratch.

Idea
----
Same squared-error line as ordinary least squares, with a penalty on the
slopes. The intercept is not penalized. Columns are standardized inside
``fit``, then mapped back by ``get_params``.

Math
----
Ridge, solved in one linear system:

    (1/2) ||y - b - X w||^2 + (alpha/2) ||w||^2

Lasso, fit by coordinate descent:

    (1/2) ||y - b - X w||^2 + alpha ||w||_1

The soft-threshold of rho at level alpha is sign(rho) * max(|rho| - alpha, 0).
"""

import numpy as np


# 1. Shared scaling ----------------------------------------------------------
def _as_2d(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        return X.reshape(-1, 1)
    return X


def _prepare(X, y):
    X = _as_2d(X)
    y = np.asarray(y, dtype=float).reshape(-1)
    mean = np.mean(X, axis=0)
    scale = np.std(X, axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    X_scaled = (X - mean) / scale
    return X_scaled, y, mean, scale


def _soft_threshold(value, level):
    return np.sign(value) * np.maximum(np.abs(value) - level, 0.0)


def _original_scale(weights, intercept, mean, scale):
    slope = weights / scale
    return slope, float(intercept - np.sum(slope * mean))


# 2. Ridge -------------------------------------------------------------------
class RidgeRegression:
    """L2-penalized least squares. ``alpha=0`` is ordinary least squares."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = None
        self.mean_ = None
        self.scale_ = None

    def fit(self, X, y):
        X_scaled, y, self.mean_, self.scale_ = _prepare(X, y)
        self.intercept_ = float(np.mean(y))
        centered = y - self.intercept_
        if self.alpha == 0:
            self.coef_ = np.linalg.lstsq(X_scaled, centered, rcond=None)[0]
            return self
        gram = X_scaled.T @ X_scaled
        penalty = self.alpha * np.eye(X_scaled.shape[1])
        self.coef_ = np.linalg.solve(gram + penalty, X_scaled.T @ centered)
        return self

    def predict(self, X):
        if self.coef_ is None:
            raise RuntimeError("Call fit before predict.")
        X_scaled = (_as_2d(X) - self.mean_) / self.scale_
        return X_scaled @ self.coef_ + self.intercept_

    def get_params(self):
        """Slope and intercept on the original feature scale."""
        return _original_scale(self.coef_, self.intercept_, self.mean_, self.scale_)


# 3. Lasso -------------------------------------------------------------------
class LassoRegression:
    """L1-penalized least squares via coordinate descent."""

    def __init__(self, alpha=1.0, n_iterations=200):
        self.alpha = alpha
        self.n_iterations = n_iterations
        self.coef_ = None
        self.intercept_ = None
        self.mean_ = None
        self.scale_ = None

    def fit(self, X, y):
        X_scaled, y, self.mean_, self.scale_ = _prepare(X, y)
        self.intercept_ = float(np.mean(y))
        centered = y - self.intercept_
        weights = np.zeros(X_scaled.shape[1])
        for _ in range(self.n_iterations):
            for j in range(X_scaled.shape[1]):
                residual = centered - X_scaled @ weights
                rho = X_scaled[:, j] @ (residual + weights[j] * X_scaled[:, j])
                norm = X_scaled[:, j] @ X_scaled[:, j]
                if norm > 0:
                    weights[j] = _soft_threshold(rho, self.alpha) / norm
        self.coef_ = weights
        return self

    def predict(self, X):
        if self.coef_ is None:
            raise RuntimeError("Call fit before predict.")
        X_scaled = (_as_2d(X) - self.mean_) / self.scale_
        return X_scaled @ self.coef_ + self.intercept_

    def get_params(self):
        """Slope and intercept on the original feature scale."""
        return _original_scale(self.coef_, self.intercept_, self.mean_, self.scale_)


# 4. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = 1.0 + 2.0 * X[:, 0]
    ridge = RidgeRegression(alpha=0.5).fit(X, y)
    lasso = LassoRegression(alpha=0.5).fit(X, y)
    print("ridge", ridge.get_params()[0])
    print("lasso", lasso.get_params()[0])


if __name__ == "__main__":
    _demo()
