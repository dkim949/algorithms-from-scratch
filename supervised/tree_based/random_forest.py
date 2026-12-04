"""Random forest classifier from scratch.

Idea
----
Fit several CART trees on bootstrap rows and a random subset of columns.
A prediction is the majority vote. Ties go to the smaller label, the same
rule the single tree uses.

Math
----
Each tree minimizes Gini impurity on its own sample. The forest does not
average impurities. It averages decisions:

    y_hat = mode{ h_b(x) : b = 1..B }
"""

import numpy as np

try:
    from supervised.tree_based.decision_tree import DecisionTreeClassifier
except ImportError:  # notebook started inside this directory
    from decision_tree import DecisionTreeClassifier


# 1. Model -------------------------------------------------------------------
class RandomForestClassifier:
    """Bootstrap aggregation of depth-limited classification trees."""

    def __init__(
        self,
        n_estimators=15,
        max_depth=3,
        max_features=None,
        min_samples_split=2,
        seed=0,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.seed = seed
        self.trees_ = []
        self.features_ = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_rows, n_features = X.shape
        rng = np.random.default_rng(self.seed)
        n_columns = self.max_features
        if n_columns is None:
            n_columns = max(1, int(np.sqrt(n_features)))
        n_columns = min(n_columns, n_features)
        self.trees_ = []
        self.features_ = []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, n_rows, size=n_rows)
            columns = np.sort(rng.choice(n_features, size=n_columns, replace=False))
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                seed=0,
            )
            tree.fit(X[rows][:, columns], y[rows])
            self.trees_.append(tree)
            self.features_.append(columns)
        return self

    def predict(self, X):
        """Majority vote across trees. A tie uses the smaller label."""
        if not self.trees_:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X, dtype=float)
        votes = np.column_stack(
            [tree.predict(X[:, columns]) for tree, columns in zip(self.trees_, self.features_)]
        )
        labels = []
        for row in votes:
            values, counts = np.unique(row, return_counts=True)
            labels.append(values[np.argmax(counts)])
        return np.asarray(labels)


# 2. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 2))
    y = (X[:, 0] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=11, max_depth=2, seed=0)
    model.fit(X, y)
    print(np.mean(model.predict(X) == y))


if __name__ == "__main__":
    _demo()
