"""K-means should recover well-separated blobs up to a label swap."""

import numpy as np

from unsupervised.clustering.k_means import KMeans


def test_two_blobs_are_pure():
    rng = np.random.default_rng(0)
    left = rng.normal(loc=(0.0, 0.0), scale=0.15, size=(25, 2))
    right = rng.normal(loc=(6.0, 0.0), scale=0.15, size=(25, 2))
    X = np.vstack([left, right])
    labels = KMeans(n_clusters=2, n_iterations=20, seed=0).fit_predict(X)
    assert len(np.unique(labels[:25])) == 1
    assert len(np.unique(labels[25:])) == 1
    assert labels[0] != labels[-1]


def test_seed_reproduces_centers():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 2))
    first = KMeans(n_clusters=3, seed=5).fit(X)
    again = KMeans(n_clusters=3, seed=5).fit(X)
    assert np.allclose(first.cluster_centers_, again.cluster_centers_)
