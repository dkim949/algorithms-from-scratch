"""Gradient descent should recover the same line as the normal equation."""

from pathlib import Path

import numpy as np

from supervised.linear_models.linear_regression_gradient_descent import (
    LinearRegressionGradientDescent,
)
from supervised.linear_models.linear_regression_normal_equation import (
    LinearRegressionNormalEquation,
)

ROOT = Path(__file__).resolve().parents[1]


def _line(n_rows=120):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n_rows, 3))
    X[:, 0] *= 40.0
    slope = np.array([1.5, -2.0, 0.25])
    y = 0.5 + X @ slope
    return X, y, slope


def test_gradient_descent_matches_normal_equation():
    X, y, slope = _line()
    gd = LinearRegressionGradientDescent(learning_rate=0.2, n_iterations=2000, seed=0)
    ne = LinearRegressionNormalEquation()
    gd.fit(X, y)
    ne.fit(X, y)

    assert np.allclose(gd.predict(X), ne.predict(X), atol=1e-4)
    ne_slope, ne_intercept = ne.get_params()
    gd_slope, gd_intercept = gd.get_params()
    assert np.allclose(ne_slope, slope, atol=1e-6)
    assert abs(ne_intercept - 0.5) < 1e-6
    assert np.allclose(gd_slope, slope, atol=1e-3)
    assert abs(gd_intercept - 0.5) < 1e-3


def test_seed_fixes_the_initial_cost():
    X, y, _slope = _line()
    first = LinearRegressionGradientDescent(learning_rate=0.2, n_iterations=30, seed=1)
    again = LinearRegressionGradientDescent(learning_rate=0.2, n_iterations=30, seed=1)
    other = LinearRegressionGradientDescent(learning_rate=0.2, n_iterations=30, seed=2)
    first.fit(X, y)
    again.fit(X, y)
    other.fit(X, y)

    assert np.allclose(first.cost_history, again.cost_history)
    assert first.cost_history[0] != other.cost_history[0]


def test_column_shaped_target_matches_a_flat_target():
    X, y, slope = _line()
    flat = LinearRegressionNormalEquation()
    column = LinearRegressionNormalEquation()
    flat.fit(X, y)
    column.fit(X, y.reshape(-1, 1))
    assert np.allclose(flat.get_params()[0], slope, atol=1e-6)
    assert np.allclose(column.predict(X), flat.predict(X), atol=1e-8)


def test_fit_does_not_import_sklearn():
    for name in (
        "linear_regression_gradient_descent.py",
        "linear_regression_normal_equation.py",
    ):
        source = (ROOT / "supervised" / "linear_models" / name).read_text(encoding="utf-8")
        library_code = source.split("if __name__")[0]
        assert "sklearn" not in library_code
