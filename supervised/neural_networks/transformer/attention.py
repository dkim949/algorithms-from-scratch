"""Scaled dot-product and multi-head attention from scratch.

Idea
----
Each query takes a weighted sum of values. The weights are a softmax over
scores, and each score is a dot product of a query and a key, divided by
sqrt(d_k) so the softmax does not saturate as the key dimension grows.
A causal mask sets future scores to negative infinity before the softmax.

Math
----
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

Multi-head attention splits the projected queries, keys, and values into
``n_heads`` blocks, runs attention on each block, concatenates, and applies
``W_o``. ``causal_mask(n)`` is True on and below the diagonal.
"""

import numpy as np


# 1. Scores ------------------------------------------------------------------
def softmax(scores, axis=-1):
    shifted = scores - np.max(scores, axis=axis, keepdims=True)
    exponential = np.exp(shifted)
    return exponential / np.sum(exponential, axis=axis, keepdims=True)


def scaled_dot_product_attention(query, key, value, mask=None):
    """Attention for shapes (..., sequence, dim).

    ``mask`` is broadcastable to the score matrix. True keeps a score.
    """
    scores = query @ np.swapaxes(key, -1, -2) / np.sqrt(query.shape[-1])
    if mask is not None:
        mask = np.broadcast_to(mask, scores.shape)
        if not np.all(np.any(mask, axis=-1)):
            raise ValueError("Each query needs at least one visible key.")
        scores = np.where(mask, scores, -np.inf)
    weights = softmax(scores)
    return weights @ value, weights


def causal_mask(length):
    """Boolean mask of shape (length, length). Future positions are False."""
    return np.tril(np.ones((length, length), dtype=bool))


# 2. Heads -------------------------------------------------------------------
def multi_head_attention(x, w_q, w_k, w_v, w_o, n_heads, mask=None):
    """One sequence, shape (sequence, d_model).

    Returns the mixed sequence and the per-head weights of shape
    (n_heads, sequence, sequence).
    """
    sequence, d_model = x.shape
    if d_model % n_heads != 0:
        raise ValueError("d_model must be divisible by n_heads.")
    head_dim = d_model // n_heads

    def split(projected):
        return projected.reshape(sequence, n_heads, head_dim).transpose(1, 0, 2)

    context, weights = scaled_dot_product_attention(
        split(x @ w_q),
        split(x @ w_k),
        split(x @ w_v),
        mask,
    )
    merged = context.transpose(1, 0, 2).reshape(sequence, d_model)
    return merged @ w_o, weights


# 3. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    tokens = rng.normal(size=(4, 8))
    eye = np.eye(8)
    mixed, weights = multi_head_attention(
        tokens, eye, eye, eye, eye, n_heads=2, mask=causal_mask(4)
    )
    print(mixed.shape, weights.shape)


if __name__ == "__main__":
    _demo()
