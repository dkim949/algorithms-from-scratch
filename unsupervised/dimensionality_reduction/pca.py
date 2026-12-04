"""Principal component analysis from scratch.

Idea
----
Center the columns, then take the right singular vectors of that matrix.
Projecting onto the first components keeps the directions of largest variance.

Math
----
    X_c = X - mean(X)
    X_c = U S V^T

The components are the leading rows of V^T. Explained variance along
component k is s_k^2 / (n - 1). The ratio divides by the sum over every
component, not only the ones you keep.
"""

import numpy as np


# 1. Model -------------------------------------------------------------------
class PCA:
    """Linear projection onto the top singular vectors."""

    def __init__(self, n_components=2):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        centered = X - self.mean_
        _u, singular, vt = np.linalg.svd(centered, full_matrices=False)
        n_rows = len(X)
        variance = (singular**2) / max(n_rows - 1, 1)
        total = float(np.sum(variance))
        k = min(self.n_components, vt.shape[0])
        self.components_ = vt[:k]
        self.explained_variance_ = variance[:k]
        self.explained_variance_ratio_ = variance[:k] / total if total else variance[:k]
        return self

    def transform(self, X):
        if self.components_ is None:
            raise RuntimeError("Call fit before transform.")
        centered = np.asarray(X, dtype=float) - self.mean_
        return centered @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# 2. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(30, 1))
    X = latent @ np.array([[3.0, 0.0, 0.0]])
    model = PCA(n_components=1).fit(X)
    print(model.explained_variance_ratio_)


if __name__ == "__main__":
    _demo()
