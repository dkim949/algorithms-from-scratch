"""A depth-limited CART classifier should separate a stump from XOR."""

import numpy as np
import pytest

from supervised.tree_based.decision_tree import DecisionTreeClassifier


def test_depth_one_tree_matches_the_notebook_stump():
    X = np.array(
        [
            [5.1, 1.4],
            [4.9, 1.5],
            [6.0, 4.5],
            [6.1, 4.7],
            [5.0, 1.3],
            [6.2, 4.6],
        ]
    )
    y = np.array([0, 0, 1, 1, 0, 1])
    model = DecisionTreeClassifier(max_depth=1)
    model.fit(X, y)
    X_test = np.array([[5.0, 1.2], [6.3, 4.9], [5.5, 2.0]])
    assert np.array_equal(model.predict(X_test), np.array([0, 1, 1]))


def test_second_split_separates_the_side_a_stump_leaves_mixed():
    # A greedy Gini split must reduce impurity. XOR does not: every first
    # cut stays at the parent impurity, so the root never splits. This set
    # does. The first cut isolates class 0; depth 2 separates classes 1 and 2.
    X = np.array(
        [
            [-1.0, 0.0],
            [-2.0, 5.0],
            [1.0, -1.0],
            [2.0, -2.0],
            [1.0, 1.0],
            [2.0, 3.0],
        ]
    )
    y = np.array([0, 0, 1, 1, 2, 2])
    stump = DecisionTreeClassifier(max_depth=1)
    tree = DecisionTreeClassifier(max_depth=2)
    stump.fit(X, y)
    tree.fit(X, y)
    assert not np.array_equal(stump.predict(X), y)
    assert np.array_equal(tree.predict(X), y)


def test_predict_before_fit_raises():
    model = DecisionTreeClassifier()
    with pytest.raises(RuntimeError):
        model.predict(np.zeros((2, 2)))


def test_pure_node_predicts_that_class():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([3, 3, 3])
    model = DecisionTreeClassifier(max_depth=4)
    model.fit(X, y)
    assert np.array_equal(model.predict(X), y)
