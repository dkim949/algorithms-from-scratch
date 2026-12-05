"""A small forest should vote its way to a pure labeling and a fixed seed."""

import numpy as np

from supervised.tree_based.random_forest import RandomForestClassifier


def _blobs():
    rng = np.random.default_rng(0)
    left = rng.normal(loc=(-2.0, 0.0), scale=0.3, size=(30, 2))
    right = rng.normal(loc=(2.0, 0.0), scale=0.3, size=(30, 2))
    X = np.vstack([left, right])
    y = np.array([0] * 30 + [1] * 30)
    return X, y


def test_forest_separates_two_blobs():
    X, y = _blobs()
    model = RandomForestClassifier(n_estimators=11, max_depth=2, max_features=2, seed=0)
    model.fit(X, y)
    assert np.mean(model.predict(X) == y) == 1.0


def test_seed_reproduces_the_vote():
    X, y = _blobs()
    first = RandomForestClassifier(n_estimators=7, max_depth=3, seed=3).fit(X, y)
    again = RandomForestClassifier(n_estimators=7, max_depth=3, seed=3).fit(X, y)
    other = RandomForestClassifier(n_estimators=7, max_depth=3, seed=4).fit(X, y)
    assert np.array_equal(first.predict(X), again.predict(X))
    # Different seeds draw different bootstraps. The trees themselves differ
    # even when the majority vote happens to agree.
    same_features = all(
        np.array_equal(a, b) for a, b in zip(first.features_, other.features_)
    )
    assert not same_features
