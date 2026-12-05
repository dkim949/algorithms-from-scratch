"""K-means from scratch.

Idea
----
Alternate two steps: assign each row to the nearest center, then move each
center to the mean of its rows. The first centers are distinct rows drawn
with ``seed``.

Math
----
The objective is the within-cluster sum of squares,

    J = sum_i ||x_i - mu_{c(i)}||^2

Assignment uses Euclidean distance. An empty cluster is reseeded to a
random row so the mean stays defined.
"""

import numpy as np


# 1. Model -------------------------------------------------------------------
class KMeans:
    """Lloyd's algorithm with seeded initialization."""

    def __init__(self, n_clusters=3, n_iterations=50, seed=0):
        self.n_clusters = n_clusters
        self.n_iterations = n_iterations
        self.seed = seed
        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n_rows = len(X)
        if self.n_clusters > n_rows:
            raise ValueError("n_clusters cannot exceed the number of rows.")
        rng = np.random.default_rng(self.seed)
        initial = rng.choice(n_rows, size=self.n_clusters, replace=False)
        centers = X[initial].copy()
        labels = np.zeros(n_rows, dtype=int)
        for _ in range(self.n_iterations):
            distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
            labels = np.argmin(distances, axis=1)
            for cluster in range(self.n_clusters):
                members = X[labels == cluster]
                if len(members) == 0:
                    centers[cluster] = X[rng.integers(0, n_rows)]
                else:
                    centers[cluster] = members.mean(axis=0)
        self.cluster_centers_ = centers
        labels = self.predict(X)
        self.labels_ = labels
        self.inertia_ = float(
            np.sum((X - centers[labels]) ** 2)
        )
        return self

    def predict(self, X):
        if self.cluster_centers_ is None:
            raise RuntimeError("Call fit before predict.")
        X = np.asarray(X, dtype=float)
        distances = np.linalg.norm(X[:, None, :] - self.cluster_centers_[None, :, :], axis=2)
        return np.argmin(distances, axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_


# 2. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    blobs = [rng.normal(loc=center, scale=0.2, size=(15, 2)) for center in ((0, 0), (3, 3))]
    X = np.vstack(blobs)
    labels = KMeans(n_clusters=2, seed=0).fit_predict(X)
    print(labels)


if __name__ == "__main__":
    _demo()
