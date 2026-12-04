"""Ridge matches least squares at alpha 0. Lasso drops unused columns."""

import numpy as np

from supervised.linear_models.linear_regression_normal_equation import (
    LinearRegressionNormalEquation,
)
from supervised.linear_models.ridge_lasso_regression import (
    LassoRegression,
    RidgeRegression,
)


def test_ridge_with_zero_penalty_matches_the_normal_equation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 3))
    X[:, 0] *= 6
    slope = np.array([1.5, -2.0, 0.4])
    y = 0.3 + X @ slope
    ridge = RidgeRegression(alpha=0.0).fit(X, y)
    ordinary = LinearRegressionNormalEquation().fit(X, y)
    assert np.allclose(ridge.predict(X), ordinary.predict(X), atol=1e-6)
    hat, intercept = ridge.get_params()
    assert np.allclose(hat, slope, atol=1e-6)
    assert abs(intercept - 0.3) < 1e-6


def test_ridge_shrinks_slopes():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 2))
    y = X @ np.array([3.0, -1.0])
    free = RidgeRegression(alpha=0.0).fit(X, y)
    shrunk = RidgeRegression(alpha=20.0).fit(X, y)
    assert np.linalg.norm(shrunk.coef_) < np.linalg.norm(free.coef_)


def test_lasso_zeros_irrelevant_orthogonal_features():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(100, 3))
    orthogonal, _ = np.linalg.qr(raw)
    y = 2.0 * orthogonal[:, 0]
    model = LassoRegression(alpha=0.5, n_iterations=50).fit(orthogonal, y)
    slope, _intercept = model.get_params()
    assert abs(slope[0]) > abs(slope[1])
    assert abs(slope[1]) < 1e-8
    assert abs(slope[2]) < 1e-8
