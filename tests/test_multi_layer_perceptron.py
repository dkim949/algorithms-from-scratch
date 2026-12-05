"""The NumPy MLP should reduce squared error on a bounded target."""

import numpy as np

from supervised.neural_networks.mlp.multi_layer_perceptron import MLP


def test_training_loss_falls():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 2))
    y = np.tanh(X @ np.array([0.8, -0.4])).reshape(-1, 1)
    model = MLP([2, 4, 1], seed=0)
    losses, _weights = model.train(X, y, epochs=200, learning_rate=0.05, verbose=False)
    assert losses[-1] < losses[0]


def test_seed_fixes_the_initial_weights():
    first = MLP([3, 4, 1], seed=7)
    again = MLP([3, 4, 1], seed=7)
    other = MLP([3, 4, 1], seed=8)
    assert np.allclose(first.weights[0], again.weights[0])
    assert not np.allclose(first.weights[0], other.weights[0])


def test_two_output_gradient_matches_finite_differences():
    x = np.array([[0.5], [1.0]])
    y = np.array([[1.0, -0.5], [0.2, 0.8]])
    model = MLP([1, 2], seed=2)
    original = model.weights[0].copy()
    numerical = np.zeros_like(original)
    step = 1e-6
    for j in range(2):
        model.weights[0][0, j] = original[0, j] + step
        plus = np.mean((model.predict(x) - y) ** 2)
        model.weights[0][0, j] = original[0, j] - step
        minus = np.mean((model.predict(x) - y) ** 2)
        numerical[0, j] = (plus - minus) / (2 * step)
        model.weights[0][:] = original
    model.forward(x)
    model.backward(x, y, learning_rate=1.0)
    np.testing.assert_allclose(original - model.weights[0], numerical)
