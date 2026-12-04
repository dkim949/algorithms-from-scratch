"""Linear regression by gradient descent.

Idea
----
Fit a line (or a hyperplane) by walking downhill on mean squared error.
Each input column is standardized inside ``fit`` so a large feature does
not dominate the step size. The intercept is a column of ones and is not
standardized.

Math
----
After standardization, predictions and the loss are

    y_hat = X_b theta
    J(theta) = (1 / m) * ||y_hat - y||^2

with ``X_b = [1, X_scaled]``. The gradient step is

    theta := theta - alpha * (2 / m) * X_b^T (y_hat - y)

``get_params`` maps theta back to the original feature scale.
"""

import numpy as np


# 1. Standardization ---------------------------------------------------------
# Same column scaling as linear_regression_normal_equation.py. Kept in this
# file so the notebook can import the module from this directory.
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


def _standardize_apply(X, mean, scale):
    return (X - mean) / scale


# 2. Model -------------------------------------------------------------------
class LinearRegressionGradientDescent:
    """Ordinary least squares trained with batch gradient descent."""

    def __init__(self, learning_rate=0.01, n_iterations=1000, seed=0):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.seed = seed
        self.theta = None
        self.mean_ = None
        self.scale_ = None
        self.cost_history = []

    def fit(self, X, y):
        """Standardize X, then descend from a seeded normal initialization."""
        X = _as_2d(X)
        y = _as_1d(y)
        self.mean_, self.scale_ = _standardize_fit(X)
        X_scaled = _standardize_apply(X, self.mean_, self.scale_)
        X_b = np.c_[np.ones((X_scaled.shape[0], 1)), X_scaled]

        rng = np.random.default_rng(self.seed)
        self.theta = rng.normal(size=X_b.shape[1])
        self.cost_history = []

        m = X_b.shape[0]
        for _ in range(self.n_iterations):
            error = X_b @ self.theta - y
            self.cost_history.append(float(np.mean(error**2)))
            gradient = (2 / m) * (X_b.T @ error)
            self.theta -= self.learning_rate * gradient
        return self

    def predict(self, X):
        """Predict from features on the original scale."""
        if self.theta is None:
            raise RuntimeError("Call fit before predict.")
        X_scaled = _standardize_apply(_as_2d(X), self.mean_, self.scale_)
        X_b = np.c_[np.ones((X_scaled.shape[0], 1)), X_scaled]
        return X_b @ self.theta

    def get_params(self):
        """Slope and intercept on the original feature scale."""
        if self.theta is None:
            raise RuntimeError("Call fit before get_params.")
        slope = self.theta[1:] / self.scale_
        intercept = self.theta[0] - np.sum(slope * self.mean_)
        return slope, float(intercept)


# 3. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 1)) * 10
    y = 1.5 + 2.0 * X[:, 0]
    model = LinearRegressionGradientDescent(learning_rate=0.1, n_iterations=400, seed=0)
    model.fit(X, y)
    slope, intercept = model.get_params()
    print(f"slope={slope[0]:.4f} intercept={intercept:.4f}")


if __name__ == "__main__":
    _demo()
