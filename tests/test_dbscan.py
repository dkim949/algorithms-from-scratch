"""DBSCAN should keep dense blobs and mark an isolated row as noise."""

import numpy as np

from unsupervised.clustering.dbscan import DBSCAN


def test_two_blobs_and_one_outlier():
    rng = np.random.default_rng(0)
    first = rng.normal(loc=(0.0, 0.0), scale=0.05, size=(12, 2))
    second = rng.normal(loc=(5.0, 0.0), scale=0.05, size=(12, 2))
    outlier = np.array([[2.5, 3.0]])
    X = np.vstack([first, second, outlier])
    labels = DBSCAN(eps=0.4, min_samples=4).fit_predict(X)
    assert labels[-1] == -1
    assert len(np.unique(labels[:12])) == 1
    assert len(np.unique(labels[12:24])) == 1
    assert labels[0] != labels[12]
    assert len(np.unique(labels)) == 3
