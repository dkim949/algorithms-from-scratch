"""Attention should match the scaled-dot-product formula and hide future tokens."""

import numpy as np
import pytest

from supervised.neural_networks.transformer.attention import (
    causal_mask,
    multi_head_attention,
    scaled_dot_product_attention,
    softmax,
)


def test_scaled_dot_product_matches_the_formula():
    query = np.array([[1.0, 0.0], [0.0, 1.0]])
    key = query.copy()
    value = np.array([[2.0, 0.0], [0.0, 3.0]])
    output, weights = scaled_dot_product_attention(query, key, value)
    scores = query @ key.T / np.sqrt(2.0)
    expected = softmax(scores) @ value
    assert np.allclose(output, expected)
    assert np.allclose(weights.sum(axis=-1), 1.0)


def test_causal_mask_hides_future_tokens():
    rng = np.random.default_rng(0)
    tokens = rng.normal(size=(4, 4))
    eye = np.eye(4)
    mask = causal_mask(4)
    first, _weights = multi_head_attention(tokens, eye, eye, eye, eye, n_heads=2, mask=mask)
    edited = tokens.copy()
    edited[-1] += 5.0
    second, _weights = multi_head_attention(edited, eye, eye, eye, eye, n_heads=2, mask=mask)
    assert np.allclose(first[0], second[0])
    assert not np.allclose(first[-1], second[-1])


def test_one_head_with_identity_maps_matches_scaled_attention():
    rng = np.random.default_rng(1)
    tokens = rng.normal(size=(3, 4))
    eye = np.eye(4)
    mixed, _weights = multi_head_attention(tokens, eye, eye, eye, eye, n_heads=1)
    direct, _direct_weights = scaled_dot_product_attention(tokens, tokens, tokens)
    assert np.allclose(mixed, direct)


def test_mask_excludes_even_a_higher_logit_and_rejects_empty_rows():
    q = np.ones((1, 1))
    k = np.array([[-2e9], [0.]])
    v = np.array([[1.], [9.]])
    output, weights = scaled_dot_product_attention(q, k, v, [[True, False]])
    np.testing.assert_array_equal(output, [[1.]])
    np.testing.assert_array_equal(weights, [[1., 0.]])
    with pytest.raises(ValueError, match="visible key"):
        scaled_dot_product_attention(q, k, v, [[False, False]])
