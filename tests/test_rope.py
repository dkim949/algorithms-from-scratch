import numpy as np
import pytest

from llm.model_from_scratch.rope import apply_rope


def test_half_split_matches_complex_rotation_and_preserves_norm():
    x = np.random.default_rng(42).normal(size=(2, 3, 5, 4))
    positions = np.arange(5)
    rotated = apply_rope(x, positions)
    z = x[..., :2] + 1j * x[..., 2:]
    expected = z * np.exp(1j * positions[:, None] * [1., 0.01])
    np.testing.assert_allclose(rotated[..., :2], expected.real)
    np.testing.assert_allclose(rotated[..., 2:], expected.imag)
    np.testing.assert_allclose(np.linalg.norm(rotated, axis=-1), np.linalg.norm(x, axis=-1))


def test_scores_depend_on_relative_positions():
    q, k = np.random.default_rng(7).normal(size=(2, 1, 8))
    def score(i, j):
        return np.sum(apply_rope(q, [i]) * apply_rope(k, [j]))
    np.testing.assert_allclose(score(5, 2), score(40, 37))


def test_odd_head_dimension_is_rejected():
    with pytest.raises(ValueError, match="even"):
        apply_rope(np.ones((2, 3)), [0, 1])
