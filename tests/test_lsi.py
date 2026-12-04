"""Documents that share a topic should be closer after LSI than documents that do not."""

import numpy as np

from unsupervised.latent_semantic_indexing import LatentSemanticIndexing, build_tfidf


def _cosine(left, right):
    return float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-12))


def test_same_topic_documents_are_closer():
    documents = [
        "cat dog cat",
        "dog cat dog",
        "car road car",
        "road car road",
    ]
    matrix, vocabulary = build_tfidf(documents)
    assert "cat" in vocabulary and "car" in vocabulary
    coordinates = LatentSemanticIndexing(n_components=2).fit_transform(matrix)
    assert _cosine(coordinates[0], coordinates[1]) > _cosine(coordinates[0], coordinates[2])
    assert _cosine(coordinates[2], coordinates[3]) > _cosine(coordinates[2], coordinates[0])


def test_truncated_svd_rank():
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(6, 5))
    model = LatentSemanticIndexing(n_components=2).fit(matrix)
    assert model.transform(matrix).shape == (6, 2)
    assert len(model.singular_values_) == 2
