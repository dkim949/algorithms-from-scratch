"""Binary logistic regression from scratch.

Idea
----
Map a linear score through a sigmoid so the output is a probability.
Gradient descent minimizes binary cross-entropy. Columns are standardized
inside ``fit``. The intercept is an extra column of ones and is not scaled.

Math
----
    p = sigmoid(X_b theta)
    J = -mean(y log p + (1 - y) log(1 - p))
    theta := theta - alpha * (1 / m) * X_b^T (p - y)
"""

import numpy as np


# 1. Standardization and link -----------------------------------------------
def _as_2d(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        return X.reshape(-1, 1)
    return X


def _as_1d(y):
    return np.asarray(y, dtype=float).reshape(-1)


def _standardize_fit(X):
    mean = np.mean(X, axis=0)
    scale = np.std(X, axis=0)
    return mean, np.where(scale == 0, 1.0, scale)


def _sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


# 2. Model -------------------------------------------------------------------
class LogisticRegression:
    """Binary classifier trained with batch gradient descent."""

    def __init__(self, learning_rate=0.1, n_iterations=1000, seed=0):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.seed = seed
        self.theta = None
        self.mean_ = None
        self.scale_ = None

    def fit(self, X, y):
        """Fit on labels in {0, 1}."""
        X = _as_2d(X)
        y = _as_1d(y)
        self.mean_, self.scale_ = _standardize_fit(X)
        X_scaled = (X - self.mean_) / self.scale_
        X_b = np.c_[np.ones((len(X_scaled), 1)), X_scaled]
        rng = np.random.default_rng(self.seed)
        self.theta = rng.normal(scale=0.01, size=X_b.shape[1])
        m = len(y)
        for _ in range(self.n_iterations):
            probability = _sigmoid(X_b @ self.theta)
            gradient = (X_b.T @ (probability - y)) / m
            self.theta -= self.learning_rate * gradient
        return self

    def _design(self, X):
        X_scaled = (_as_2d(X) - self.mean_) / self.scale_
        return np.c_[np.ones((len(X_scaled), 1)), X_scaled]

    def predict_proba(self, X):
        """Probability of the positive class."""
        if self.theta is None:
            raise RuntimeError("Call fit before predict_proba.")
        return _sigmoid(self._design(X) @ self.theta)

    def predict(self, X):
        """Hard labels at a 0.5 threshold."""
        return (self.predict_proba(X) >= 0.5).astype(int)


# 3. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(float)
    model = LogisticRegression(learning_rate=0.5, n_iterations=400, seed=0)
    model.fit(X, y)
    accuracy = np.mean(model.predict(X) == y)
    print(f"training accuracy={accuracy:.3f}")


if __name__ == "__main__":
    _demo()
