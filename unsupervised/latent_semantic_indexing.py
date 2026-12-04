"""Latent semantic indexing from scratch.

Idea
----
Turn documents into a term matrix, weight it with TF-IDF, then keep the
leading singular vectors. Documents that share topic words land near each
other even when they do not share every word.

Math
----
For a document-term matrix X (one row per document),

    X = U S V^T

The document coordinates used here are X V_k, the same projection as a
truncated SVD. Term frequency is the count divided by the document length.
Inverse document frequency is log((1 + n) / (1 + df)) + 1.
"""

import numpy as np


# 1. TF-IDF ------------------------------------------------------------------
def _tokens(text):
    return [piece for piece in text.lower().split() if piece]


def build_tfidf(documents):
    """Return a document-term TF-IDF matrix and the sorted vocabulary."""
    tokenized = [_tokens(document) for document in documents]
    vocabulary = sorted({token for document in tokenized for token in document})
    index = {token: position for position, token in enumerate(vocabulary)}
    counts = np.zeros((len(tokenized), len(vocabulary)))
    for row, document in enumerate(tokenized):
        if not document:
            continue
        for token in document:
            counts[row, index[token]] += 1.0
        counts[row] /= len(document)
    document_frequency = np.count_nonzero(counts > 0, axis=0)
    inverse = np.log((1.0 + len(tokenized)) / (1.0 + document_frequency)) + 1.0
    return counts * inverse, vocabulary


# 2. Truncated SVD -----------------------------------------------------------
class LatentSemanticIndexing:
    """Project rows of a document-term matrix onto the top right singular vectors."""

    def __init__(self, n_components=2):
        self.n_components = n_components
        self.components_ = None
        self.singular_values_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        _u, singular, vt = np.linalg.svd(X, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.components_ = vt[:k]
        self.singular_values_ = singular[:k]
        return self

    def transform(self, X):
        if self.components_ is None:
            raise RuntimeError("Call fit before transform.")
        return np.asarray(X, dtype=float) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# 3. Demo --------------------------------------------------------------------
def _demo():
    documents = ["cats and dogs", "dogs and cats", "cars on roads", "roads and cars"]
    matrix, vocabulary = build_tfidf(documents)
    coordinates = LatentSemanticIndexing(n_components=2).fit_transform(matrix)
    print(vocabulary)
    print(coordinates.round(3))


if __name__ == "__main__":
    _demo()
