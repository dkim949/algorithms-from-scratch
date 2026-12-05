"""Elastic net sits between ridge and lasso at the two ratio extremes."""

import numpy as np

from supervised.linear_models.elastic_net import ElasticNet
from supervised.linear_models.ridge_lasso_regression import (
    LassoRegression,
    RidgeRegression,
)


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    y = 0.5 + X @ np.array([1.0, -0.5, 0.0])
    return X, y


def test_l1_ratio_one_matches_lasso():
    X, y = _data()
    elastic = ElasticNet(alpha=0.8, l1_ratio=1.0, n_iterations=300).fit(X, y)
    lasso = LassoRegression(alpha=0.8, n_iterations=300).fit(X, y)
    assert np.allclose(elastic.predict(X), lasso.predict(X), atol=1e-6)


def test_l1_ratio_zero_matches_ridge():
    X, y = _data()
    elastic = ElasticNet(alpha=1.5, l1_ratio=0.0, n_iterations=400).fit(X, y)
    ridge = RidgeRegression(alpha=1.5).fit(X, y)
    assert np.allclose(elastic.predict(X), ridge.predict(X), atol=1e-4)


def test_constant_feature_matches_dropping_that_column():
    x = np.arange(6.0)[:, None]
    y = x.ravel()
    augmented = np.c_[x, np.ones(len(x))]
    for model in (ElasticNet(l1_ratio=1), LassoRegression(), RidgeRegression(alpha=0)):
        expected = model.fit(x, y).predict(x)
        actual = model.fit(augmented, y).predict(augmented)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
