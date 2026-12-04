"""DBSCAN from scratch.

Idea
----
A core point has at least ``min_samples`` rows inside a ball of radius
``eps``, counting itself. A cluster is a core point plus every point
reachable by stepping through other core points. Anything left over is
noise and gets the label -1.

Math
----
Neighborhood of i:

    N(i) = { j : ||x_i - x_j|| <= eps }

i is core when |N(i)| >= min_samples.
"""

import numpy as np


# 1. Model -------------------------------------------------------------------
class DBSCAN:
    """Density-based clusters. Labels come from ``fit``; noise is -1."""

    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n_rows = len(X)
        distances = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        neighbors = [np.flatnonzero(distances[i] <= self.eps) for i in range(n_rows)]
        labels = np.full(n_rows, -1, dtype=int)
        visited = np.zeros(n_rows, dtype=bool)
        cluster_id = 0
        for index in range(n_rows):
            if visited[index]:
                continue
            visited[index] = True
            seed = neighbors[index]
            if len(seed) < self.min_samples:
                continue
            labels[index] = cluster_id
            queue = list(seed)
            queued = set(int(item) for item in seed)
            cursor = 0
            while cursor < len(queue):
                point = queue[cursor]
                if not visited[point]:
                    visited[point] = True
                    more = neighbors[point]
                    if len(more) >= self.min_samples:
                        for candidate in more:
                            candidate = int(candidate)
                            if candidate not in queued:
                                queued.add(candidate)
                                queue.append(candidate)
                if labels[point] == -1:
                    labels[point] = cluster_id
                cursor += 1
            cluster_id += 1
        self.labels_ = labels
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_


# 2. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    blob = rng.normal(scale=0.1, size=(12, 2))
    outlier = np.array([[5.0, 5.0]])
    labels = DBSCAN(eps=0.5, min_samples=3).fit_predict(np.vstack([blob, outlier]))
    print(labels)


if __name__ == "__main__":
    _demo()
