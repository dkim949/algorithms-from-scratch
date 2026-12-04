"""Logistic regression should separate a linear boundary and honor its seed."""

import numpy as np

from supervised.linear_models.logistic_regression import LogisticRegression


def _separable():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 2))
    X[:, 0] *= 4
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(float)
    return X, y


def test_recovers_a_linearly_separable_boundary():
    X, y = _separable()
    model = LogisticRegression(learning_rate=0.8, n_iterations=400, seed=0)
    model.fit(X, y)
    assert np.mean(model.predict(X) == y) > 0.95
    probability = model.predict_proba(X)
    assert np.all((probability > 0) & (probability < 1))


def test_seed_reproduces_the_fit():
    X, y = _separable()
    first = LogisticRegression(learning_rate=0.5, n_iterations=30, seed=1).fit(X, y)
    again = LogisticRegression(learning_rate=0.5, n_iterations=30, seed=1).fit(X, y)
    other = LogisticRegression(learning_rate=0.5, n_iterations=30, seed=2).fit(X, y)
    assert np.allclose(first.predict_proba(X), again.predict_proba(X))
    assert not np.allclose(first.theta, other.theta)
