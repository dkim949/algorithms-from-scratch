"""PCA should align with a single planted direction."""

import numpy as np

from unsupervised.dimensionality_reduction.pca import PCA


def test_first_component_matches_the_only_axis():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(40, 1))
    direction = np.array([3.0, 0.0, 0.0])
    X = latent @ direction.reshape(1, -1)
    model = PCA(n_components=1).fit(X)
    component = model.components_[0]
    cosine = abs(component @ direction) / (
        np.linalg.norm(component) * np.linalg.norm(direction)
    )
    assert cosine > 0.99
    assert model.explained_variance_ratio_[0] > 0.99


def test_full_rank_projection_reconstructs_centered_rows():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 3))
    model = PCA(n_components=3).fit(X)
    centered = X - model.mean_
    reconstructed = model.transform(X) @ model.components_
    assert np.allclose(reconstructed, centered, atol=1e-8)
    assert abs(model.explained_variance_ratio_.sum() - 1.0) < 1e-8
