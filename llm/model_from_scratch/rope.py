"""Half-split rotary positions: rotate pairs (x_i, x_{i+d/2}) by p * base^(-2i/d)."""

import numpy as np


def apply_rope(x: np.ndarray, positions: np.ndarray, base: float = 10_000.0) -> np.ndarray:
    """Rotate (..., tokens, head_dim) queries or keys at the given token positions."""
    x = np.asarray(x)
    positions = np.asarray(positions)
    if x.ndim < 2 or positions.shape != (x.shape[-2],):
        raise ValueError("Provide one position for each token.")
    head_dim = x.shape[-1]
    if head_dim == 0 or head_dim % 2:
        raise ValueError("RoPE needs a positive even head dimension.")
    if base <= 0 or not np.isfinite(base):
        raise ValueError("The frequency base must be positive and finite.")

    # 1. Each feature pair has its own angular frequency.
    frequencies = base ** (-np.arange(0, head_dim, 2) / head_dim)
    angles = positions[:, None] * frequencies
    cosine, sine = np.cos(angles), np.sin(angles)

    # 2. Apply the 2-D rotation to each pair, keeping the half-split layout.
    first, second = np.split(x, 2, axis=-1)
    return np.concatenate((first * cosine - second * sine,
                           first * sine + second * cosine), axis=-1)


if __name__ == "__main__":
    tokens = np.array([[1., 0.], [1., 0.]])
    print(apply_rope(tokens, np.array([0, 1])))
