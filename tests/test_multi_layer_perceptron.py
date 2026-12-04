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
