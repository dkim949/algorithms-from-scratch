"""Boosting should beat the training mean on a curved target."""

import numpy as np

from supervised.tree_based.gradient_boosting import GradientBoostingRegressor


def test_squared_error_falls_below_the_mean_baseline():
    X = np.linspace(-1.0, 1.0, 40).reshape(-1, 1)
    y = X[:, 0] ** 2
    model = GradientBoostingRegressor(
        n_estimators=25, learning_rate=0.3, max_depth=2, seed=0
    )
    model.fit(X, y)
    residual = np.mean((model.predict(X) - y) ** 2)
    baseline = np.mean((y - y.mean()) ** 2)
    assert residual < 0.25 * baseline


def test_fit_is_deterministic():
    X = np.linspace(0.0, 1.0, 15).reshape(-1, 1)
    y = np.sin(X[:, 0])
    first = GradientBoostingRegressor(n_estimators=5, learning_rate=0.5, seed=1)
    again = GradientBoostingRegressor(n_estimators=5, learning_rate=0.5, seed=1)
    first.fit(X, y)
    again.fit(X, y)
    assert np.allclose(first.predict(X), again.predict(X))
