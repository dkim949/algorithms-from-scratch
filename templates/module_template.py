"""Template for a from-scratch module. Copy this file and replace the model.

Idea
----
This placeholder predicts the training mean of ``y``. It exists so the file
shape is visible: docstring, numbered sections, ``fit`` / ``predict``, a
seed, and a demo. Swap the mean for the algorithm you are studying.

Math
----
The constant that minimizes squared error on the training rows is

    y_hat = (1 / m) * sum_i y_i

Nothing in the class is random. ``seed`` is accepted so a copied module
already has a place to build ``numpy.random.default_rng``.
"""

import numpy as np


# 1. Data shape --------------------------------------------------------------
def _as_1d(y):
    return np.asarray(y, dtype=float).reshape(-1)


# 2. Model -------------------------------------------------------------------
class MeanBaseline:
    """Predict the training mean for every row."""

    def __init__(self, seed=0):
        self.seed = seed
        self.mean_ = None

    def fit(self, X, y):
        """Store the mean of ``y``. ``X`` is accepted and not used."""
        del X
        self.mean_ = float(np.mean(_as_1d(y)))
        return self

    def predict(self, X):
        """Repeat the training mean once per row of ``X``."""
        if self.mean_ is None:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X)
        n_rows = X.shape[0]
        return np.full(n_rows, self.mean_)


# 3. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 2))
    y = 3.0 + rng.normal(size=20)
    model = MeanBaseline(seed=0)
    model.fit(X, y)
    print(f"training mean={model.mean_:.4f}")
    # A reference library belongs only in this demo, and only as a check.
    try:
        from sklearn.dummy import DummyRegressor
    except ImportError:
        return
    reference = DummyRegressor(strategy="mean").fit(X, y)
    gap = abs(model.predict(X)[0] - reference.predict(X)[0])
    print(f"gap versus DummyRegressor={gap:.6f}")


if __name__ == "__main__":
    _demo()
