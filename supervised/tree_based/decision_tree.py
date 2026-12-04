"""CART classifier from scratch.

Idea
----
A classification tree asks one yes/no question at a time. Each question is
a threshold on a single feature. The split that is kept is the one that
makes the two child nodes as pure as possible.

Math
----
For class proportions p_k in a node,

    Gini(S) = 1 - sum_k p_k^2

A candidate split S = L union R, with rows where ``x_j <= t`` sent left, scores

    Gini(split) = (|L| / |S|) Gini(L) + (|R| / |S|) Gini(R)

Growth stops at ``max_depth``, when a node is pure, or when a node has too
few rows to split. A leaf predicts the majority class. A tie goes to the
smaller label, so the prediction does not depend on row order.

Candidate thresholds are the observed feature values except the largest.
The largest value would put every row on the left.
"""

import numpy as np


# 1. Impurity ----------------------------------------------------------------
def _majority(y):
    labels, counts = np.unique(y, return_counts=True)
    return labels[np.argmax(counts)]


def _gini(y):
    if len(y) == 0:
        return 0.0
    _labels, counts = np.unique(y, return_counts=True)
    proportions = counts / counts.sum()
    return float(1.0 - np.sum(proportions**2))


class _Node:
    def __init__(self, prediction, feature=None, threshold=None, left=None, right=None):
        self.prediction = prediction
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right

    def is_leaf(self):
        return self.feature is None


# 2. Split search ------------------------------------------------------------
def _best_split(X, y):
    """Return feature, threshold, and left-row mask, or Nones when no split helps."""
    parent = _gini(y)
    best_score = parent
    best = (None, None, None)
    n_rows = len(y)
    for feature in range(X.shape[1]):
        values = np.unique(X[:, feature])
        for threshold in values[:-1]:
            left = X[:, feature] <= threshold
            n_left = int(left.sum())
            if n_left == 0 or n_left == n_rows:
                continue
            score = (n_left / n_rows) * _gini(y[left]) + ((n_rows - n_left) / n_rows) * _gini(y[~left])
            if score < best_score - 1e-12:
                best_score = score
                best = (feature, threshold, left)
    return best


# 3. Tree growth -------------------------------------------------------------
class DecisionTreeClassifier:
    """Binary classification tree using Gini impurity."""

    def __init__(self, max_depth=3, min_samples_split=2, seed=0):
        # Splits are deterministic. ``seed`` is accepted so this module matches
        # the shared constructor shape used by models that do sample randomness.
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.seed = seed
        self.tree_ = None

    def fit(self, X, y):
        """Grow the tree. ``X`` is numeric with shape (n_rows, n_features)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows.")
        self.tree_ = self._grow(X, y, depth=0)
        return self

    def _grow(self, X, y, depth):
        prediction = _majority(y)
        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or _gini(y) == 0.0
        ):
            return _Node(prediction)
        feature, threshold, left = _best_split(X, y)
        if feature is None:
            return _Node(prediction)
        return _Node(
            prediction,
            feature,
            threshold,
            self._grow(X[left], y[left], depth + 1),
            self._grow(X[~left], y[~left], depth + 1),
        )

    # 4. Predict -------------------------------------------------------------
    def predict(self, X):
        """Walk each row from the root to a leaf."""
        if self.tree_ is None:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_row(row, self.tree_) for row in X])

    def _predict_row(self, row, node):
        if node.is_leaf():
            return node.prediction
        if row[node.feature] <= node.threshold:
            return self._predict_row(row, node.left)
        return self._predict_row(row, node.right)


class TinyDecisionTree(DecisionTreeClassifier):
    """Depth-1 tree. This is the stump sketched in ``decision_tree.ipynb``."""

    def __init__(self, seed=0):
        super().__init__(max_depth=1, min_samples_split=2, seed=seed)


# 5. Demo --------------------------------------------------------------------
def _demo():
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
    model = TinyDecisionTree()
    model.fit(X, y)
    X_test = np.array([[5.0, 1.2], [6.3, 4.9], [5.5, 2.0]])
    print(model.predict(X_test))


if __name__ == "__main__":
    _demo()
