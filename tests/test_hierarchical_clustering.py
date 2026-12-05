"""Average linkage should merge nearby rows before distant ones."""

import numpy as np

from unsupervised.clustering.hierarchical_clustering import AgglomerativeClustering


def test_two_pairs_form_two_clusters():
    X = np.array([[0.0, 0.0], [0.2, 0.1], [5.0, 5.0], [5.1, 4.8]])
    labels = AgglomerativeClustering(n_clusters=2, linkage="average").fit_predict(X)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]


def test_single_and_complete_linkage_agree_on_this_set():
    rng = np.random.default_rng(0)
    left = rng.normal(loc=(0.0, 0.0), scale=0.05, size=(8, 2))
    right = rng.normal(loc=(4.0, 0.0), scale=0.05, size=(8, 2))
    X = np.vstack([left, right])
    for linkage in ("single", "complete", "average"):
        labels = AgglomerativeClustering(n_clusters=2, linkage=linkage).fit_predict(X)
        assert len(np.unique(labels[:8])) == 1
        assert len(np.unique(labels[8:])) == 1
        assert labels[0] != labels[-1]


def test_linkage_distinguishes_a_chain_from_a_compact_pair():
    x = np.array([[0.], [2.], [5.], [9.]])
    single = AgglomerativeClustering(n_clusters=2, linkage="single").fit_predict(x)
    complete = AgglomerativeClustering(n_clusters=2, linkage="complete").fit_predict(x)
    assert single[0] == single[2] != single[3]
    assert complete[0] != complete[2] == complete[3]
