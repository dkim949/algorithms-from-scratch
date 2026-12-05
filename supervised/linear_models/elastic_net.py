"""Elastic net regression from scratch.

Idea
----
Mix the lasso's soft threshold with ridge's quadratic penalty. ``l1_ratio=1``
is lasso. ``l1_ratio=0`` is ridge. The intercept is not penalized.

Math
----
    (1/2) ||y - b - X w||^2
        + alpha * l1_ratio * ||w||_1
        + (alpha * (1 - l1_ratio) / 2) * ||w||^2

Coordinate update for column j, with rho the inner product against the
partial residual and z = ||x_j||^2:

    w_j = soft(rho, alpha * l1_ratio) / (z + alpha * (1 - l1_ratio))
"""

import numpy as np

from supervised.linear_models.ridge_lasso_regression import (
    _as_2d,
    _original_scale,
    _prepare,
    _soft_threshold,
)


# 1. Model -------------------------------------------------------------------
class ElasticNet:
    """L1 plus L2 penalty, fit by coordinate descent."""

    def __init__(self, alpha=1.0, l1_ratio=0.5, n_iterations=200):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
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
        l1 = self.alpha * self.l1_ratio
        l2 = self.alpha * (1.0 - self.l1_ratio)
        for _ in range(self.n_iterations):
            for j in range(X_scaled.shape[1]):
                residual = centered - X_scaled @ weights
                rho = X_scaled[:, j] @ (residual + weights[j] * X_scaled[:, j])
                norm = X_scaled[:, j] @ X_scaled[:, j]
                if norm > 0:
                    weights[j] = _soft_threshold(rho, l1) / (norm + l2)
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


# 2. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2))
    y = X[:, 0]
    model = ElasticNet(alpha=0.2, l1_ratio=0.5).fit(X, y)
    print(model.get_params()[0])


if __name__ == "__main__":
    _demo()
