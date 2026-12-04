"""Exact t-SNE from scratch.

Idea
----
Give each row a Gaussian neighborhood in the original space, with the width
chosen so the neighborhood has a target perplexity. In the map, neighborhoods
are Student-t with one degree of freedom. Move the map points to make those
two neighborhood distributions close in KL divergence.

Math
----
    p_{j|i} = exp(-||x_i - x_j||^2 * beta_i) / sum_{k != i} exp(...)
    p_ij = (p_{j|i} + p_{i|j}) / (2n)
    q_ij proportional to (1 + ||y_i - y_j||^2)^{-1}

Perplexity is 2 raised to the Shannon entropy of p_{*|i}, in bits.
This is the exact (not Barnes-Hut) algorithm, so it is meant for small n.
"""

import numpy as np


# 1. High-dimensional affinities ---------------------------------------------
def _conditional_row(distance_sq, index, perplexity, n_steps=50):
    target = np.log2(perplexity)
    beta = 1.0
    beta_min = -np.inf
    beta_max = np.inf
    probabilities = np.zeros(len(distance_sq))
    for _ in range(n_steps):
        probabilities = np.exp(-distance_sq * beta)
        probabilities[index] = 0.0
        total = np.sum(probabilities)
        if not np.isfinite(total) or total <= 0:
            probabilities = np.ones(len(distance_sq))
            probabilities[index] = 0.0
            total = np.sum(probabilities)
        probabilities = probabilities / total
        positive = probabilities[probabilities > 0]
        entropy = float(-np.sum(positive * np.log2(positive)))
        gap = entropy - target
        if abs(gap) < 1e-5:
            break
        if gap > 0:
            beta_min = beta
            beta = beta * 2.0 if np.isinf(beta_max) else (beta + beta_max) / 2.0
        else:
            beta_max = beta
            beta = beta / 2.0 if np.isinf(beta_min) else (beta + beta_min) / 2.0
    return probabilities


def _joint_probabilities(X, perplexity):
    n_rows = len(X)
    sum_sq = np.sum(X**2, axis=1)
    distance_sq = sum_sq[:, None] + sum_sq[None, :] - 2.0 * X @ X.T
    np.maximum(distance_sq, 0.0, out=distance_sq)
    conditional = np.vstack(
        [_conditional_row(distance_sq[i], i, perplexity) for i in range(n_rows)]
    )
    joint = (conditional + conditional.T) / (2.0 * n_rows)
    np.fill_diagonal(joint, 0.0)
    return joint


# 2. Map ---------------------------------------------------------------------
class TSNE:
    """Exact t-SNE. ``fit_transform`` returns an (n, n_components) array."""

    def __init__(
        self,
        n_components=2,
        perplexity=30.0,
        learning_rate=100.0,
        n_iterations=250,
        momentum=0.5,
        seed=0,
    ):
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.momentum = momentum
        self.seed = seed
        self.kl_ = None
        self.embedding_ = None

    def fit_transform(self, X):
        X = np.asarray(X, dtype=float)
        n_rows = len(X)
        if self.perplexity >= n_rows:
            raise ValueError("perplexity must be smaller than the number of rows.")
        joint = np.maximum(_joint_probabilities(X, self.perplexity), 1e-12)
        rng = np.random.default_rng(self.seed)
        embedding = rng.normal(scale=1e-4, size=(n_rows, self.n_components))
        velocity = np.zeros_like(embedding)
        history = []
        for _ in range(self.n_iterations):
            sum_sq = np.sum(embedding**2, axis=1)
            distance_sq = sum_sq[:, None] + sum_sq[None, :] - 2.0 * embedding @ embedding.T
            np.maximum(distance_sq, 0.0, out=distance_sq)
            affinity = 1.0 / (1.0 + distance_sq)
            np.fill_diagonal(affinity, 0.0)
            low_dim = np.maximum(affinity / np.sum(affinity), 1e-12)
            history.append(float(np.sum(joint * np.log(joint / low_dim))))
            weight = (joint - low_dim) * affinity
            gradient = 4.0 * (np.sum(weight, axis=1)[:, None] * embedding - weight @ embedding)
            velocity = self.momentum * velocity - self.learning_rate * gradient
            embedding = embedding + velocity
        self.kl_ = history
        self.embedding_ = embedding
        return embedding


# 3. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    left = rng.normal(size=(10, 4)) + np.array([4.0, 0, 0, 0])
    right = rng.normal(size=(10, 4))
    Y = TSNE(perplexity=5, n_iterations=50, seed=0).fit_transform(np.vstack([left, right]))
    print(Y.shape, "final KL recorded")


if __name__ == "__main__":
    _demo()
