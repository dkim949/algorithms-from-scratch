"""Gradient boosting for regression from scratch.

Idea
----
Start with the mean of y. Each new tree is fit to the residual of the
current sum, and a fraction of that tree is added. The trees are regression
trees: a leaf predicts the mean of the rows that land in it, and a split
minimizes squared error.

Math
----
    F_0(x) = mean(y)
    r_m = y - F_{m-1}(x)
    F_m = F_{m-1} + learning_rate * tree_m(x)

``tree_m`` is the least-squares tree fit to ``r_m``. Splits are
deterministic, so ``seed`` is stored only to match the shared constructor.
"""

import numpy as np


# 1. Regression tree ---------------------------------------------------------
def _sse(y):
    if len(y) == 0:
        return 0.0
    return float(np.sum((y - np.mean(y)) ** 2))


class _Node:
    def __init__(self, value, feature=None, threshold=None, left=None, right=None):
        self.value = value
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right

    def is_leaf(self):
        return self.feature is None


def _best_split(X, y):
    best_score = _sse(y)
    best = (None, None, None)
    n_rows = len(y)
    for feature in range(X.shape[1]):
        values = np.unique(X[:, feature])
        for threshold in values[:-1]:
            left = X[:, feature] <= threshold
            n_left = int(left.sum())
            if n_left == 0 or n_left == n_rows:
                continue
            score = _sse(y[left]) + _sse(y[~left])
            if score < best_score - 1e-12:
                best_score = score
                best = (feature, threshold, left)
    return best


class _RegressionTree:
    def __init__(self, max_depth=2, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree_ = None

    def fit(self, X, y):
        self.tree_ = self._grow(X, y, 0)
        return self

    def _grow(self, X, y, depth):
        value = float(np.mean(y))
        if depth >= self.max_depth or len(y) < self.min_samples_split or _sse(y) == 0.0:
            return _Node(value)
        feature, threshold, left = _best_split(X, y)
        if feature is None:
            return _Node(value)
        return _Node(
            value,
            feature,
            threshold,
            self._grow(X[left], y[left], depth + 1),
            self._grow(X[~left], y[~left], depth + 1),
        )

    def predict(self, X):
        return np.array([self._row(row, self.tree_) for row in X])

    def _row(self, row, node):
        if node.is_leaf():
            return node.value
        if row[node.feature] <= node.threshold:
            return self._row(row, node.left)
        return self._row(row, node.right)


# 2. Boosting ----------------------------------------------------------------
class GradientBoostingRegressor:
    """Additive regression trees fit to squared-error residuals."""

    def __init__(self, n_estimators=40, learning_rate=0.1, max_depth=2, seed=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.seed = seed
        self.initial_ = None
        self.trees_ = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        self.initial_ = float(np.mean(y))
        prediction = np.full(len(y), self.initial_)
        self.trees_ = []
        for _ in range(self.n_estimators):
            residual = y - prediction
            tree = _RegressionTree(max_depth=self.max_depth).fit(X, residual)
            prediction = prediction + self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        if self.initial_ is None:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X, dtype=float)
        prediction = np.full(len(X), self.initial_)
        for tree in self.trees_:
            prediction = prediction + self.learning_rate * tree.predict(X)
        return prediction


# 3. Demo --------------------------------------------------------------------
def _demo():
    X = np.linspace(-1, 1, 30).reshape(-1, 1)
    y = X[:, 0] ** 2
    model = GradientBoostingRegressor(n_estimators=25, learning_rate=0.3, max_depth=2)
    model.fit(X, y)
    print(np.mean((model.predict(X) - y) ** 2))


if __name__ == "__main__":
    _demo()
