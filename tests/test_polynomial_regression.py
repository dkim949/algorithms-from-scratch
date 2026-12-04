"""A degree-2 fit should recover a quadratic with no noise."""

import numpy as np

from supervised.linear_models.polynomial_regression import PolynomialRegression


def test_recovers_a_known_quadratic():
    X = np.linspace(-1.0, 1.0, 25)
    y = 1.0 + 2.0 * X - 3.0 * X**2
    model = PolynomialRegression(degree=2).fit(X, y)
    assert np.allclose(model.coef_, [1.0, 2.0, -3.0], atol=1e-8)
    assert np.allclose(model.predict(X), y, atol=1e-8)


def test_degree_one_matches_a_straight_line():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = 4.0 + 0.5 * X[:, 0]
    model = PolynomialRegression(degree=1).fit(X, y)
    assert np.allclose(model.predict([[4.0]]), [6.0], atol=1e-8)
