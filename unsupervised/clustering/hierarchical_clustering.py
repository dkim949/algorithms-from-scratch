"""Agglomerative hierarchical clustering from scratch.

Idea
----
Start with one cluster per row. Repeatedly merge the closest pair until
``n_clusters`` remain. Distance between clusters is single (minimum),
complete (maximum), or average (mean of the pairwise distances).

Math
----
For clusters A and B and a linkage L,

    d(A, B) = L{ ||x - y|| : x in A, y in B }
"""

import numpy as np


# 1. Model -------------------------------------------------------------------
class AgglomerativeClustering:
    """Bottom-up clustering. ``labels_`` are 0 .. n_clusters-1."""

    def __init__(self, n_clusters=2, linkage="average"):
        if linkage not in {"single", "complete", "average"}:
            raise ValueError("linkage must be single, complete, or average.")
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels_ = None

    def _distance(self, pairwise, left, right):
        block = pairwise[np.ix_(left, right)]
        if self.linkage == "single":
            return float(np.min(block))
        if self.linkage == "complete":
            return float(np.max(block))
        return float(np.mean(block))

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n_rows = len(X)
        if self.n_clusters > n_rows:
            raise ValueError("n_clusters cannot exceed the number of rows.")
        pairwise = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        members = {index: [index] for index in range(n_rows)}
        active = list(range(n_rows))
        while len(active) > self.n_clusters:
            best_pair = None
            best_distance = np.inf
            for i, left_id in enumerate(active):
                for right_id in active[i + 1 :]:
                    distance = self._distance(pairwise, members[left_id], members[right_id])
                    if distance < best_distance:
                        best_distance = distance
                        best_pair = (left_id, right_id)
            left_id, right_id = best_pair
            members[left_id] = members[left_id] + members[right_id]
            del members[right_id]
            active.remove(right_id)
        labels = np.empty(n_rows, dtype=int)
        for label, group in enumerate(members.values()):
            labels[group] = label
        self.labels_ = labels
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_


# 2. Demo --------------------------------------------------------------------
def _demo():
    X = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.2, 5.1]])
    print(AgglomerativeClustering(n_clusters=2).fit_predict(X))


if __name__ == "__main__":
    _demo()
