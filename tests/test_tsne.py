"""Exact t-SNE should lower KL and keep a seeded map repeatable."""

import numpy as np

from unsupervised.dimensionality_reduction.t_sne import TSNE, _conditional_row


def _two_clusters():
    rng = np.random.default_rng(0)
    left = rng.normal(loc=(0.0, 0.0, 0.0), scale=0.15, size=(12, 3))
    right = rng.normal(loc=(6.0, 0.0, 0.0), scale=0.15, size=(12, 3))
    return np.vstack([left, right])


def test_kl_falls_and_shape_is_two_dimensional():
    X = _two_clusters()
    model = TSNE(n_components=2, perplexity=5, n_iterations=80, learning_rate=50, seed=0)
    embedding = model.fit_transform(X)
    assert embedding.shape == (len(X), 2)
    assert model.kl_[-1] < model.kl_[0]


def test_seed_reproduces_the_embedding():
    X = _two_clusters()
    kwargs = dict(perplexity=4, n_iterations=20, learning_rate=40, seed=2)
    first = TSNE(**kwargs).fit_transform(X)
    again = TSNE(**kwargs).fit_transform(X)
    assert np.allclose(first, again)


def test_separated_clusters_stay_closer_inside_than_across():
    X = _two_clusters()
    embedding = TSNE(
        perplexity=5, n_iterations=150, learning_rate=80, seed=0
    ).fit_transform(X)
    left, right = embedding[:12], embedding[12:]

    def mean_pairwise(block):
        distances = np.linalg.norm(block[:, None, :] - block[None, :, :], axis=2)
        return float(distances[np.triu_indices(len(block), k=1)].mean())

    within = 0.5 * (mean_pairwise(left) + mean_pairwise(right))
    between = float(np.linalg.norm(left.mean(0) - right.mean(0)))
    assert within < between


def test_perplexity_is_invariant_to_distance_scale():
    for scale in (1, 10_000):
        p = _conditional_row(np.array([0., 1., 4., 9., 16.]) * scale, 0, 2)
        assert p[0] == 0
        positive = p[p > 0]
        np.testing.assert_allclose(2 ** (-positive @ np.log2(positive)), 2, atol=2e-5)
