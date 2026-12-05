"""Multilayer perceptron from scratch.

Idea
----
A stack of affine maps and tanh nonlinearities. Training minimizes squared
error with backpropagation.

Math
----
For layer i,

    Z_i = A_{i-1} W_i + b_i
    A_i = tanh(Z_i)

The loss on a batch of m rows with k outputs is

    J = (1 / (m * k)) * ||A_L - y||^2

Weights use He initialization from ``numpy.random.default_rng(seed)``.
"""

import numpy as np


# 1. Model -------------------------------------------------------------------
class MLP:
    """Feedforward network with tanh hidden units and squared error."""

    def __init__(self, layer_sizes, seed=0):
        """``layer_sizes`` is one width per layer, input first and output last.

        Example: ``[4, 6, 3, 2]`` is 4 inputs, two hidden layers, and 2 outputs.
        """
        self.layer_sizes = list(layer_sizes)
        self.n_layers = len(layer_sizes) - 1
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for i in range(self.n_layers):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            weight = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            bias = np.zeros(fan_out)
            self.weights.append(weight)
            self.biases.append(bias)

    def tanh(self, x):
        return np.tanh(x)

    def tanh_derivative(self, x):
        return 1.0 - np.tanh(x) ** 2

    # 2. Forward and backward ------------------------------------------------
    def forward(self, X):
        """Return the network output and store activations for the backward pass."""
        self.activations = [X]
        self.z_values = []
        activation = X
        for i in range(self.n_layers):
            pre_activation = activation @ self.weights[i] + self.biases[i]
            self.z_values.append(pre_activation)
            activation = self.tanh(pre_activation)
            self.activations.append(activation)
        return activation

    def backward(self, X, y, learning_rate=0.01):
        """One full-batch gradient step on squared error."""
        prediction = self.activations[-1]
        grad_activation = 2.0 * (prediction - y) / prediction.size
        for i in reversed(range(self.n_layers)):
            grad_pre = grad_activation * self.tanh_derivative(self.z_values[i])
            grad_weight = self.activations[i].T @ grad_pre
            grad_bias = np.sum(grad_pre, axis=0)
            if i > 0:
                grad_activation = grad_pre @ self.weights[i].T
            self.weights[i] -= learning_rate * grad_weight
            self.biases[i] -= learning_rate * grad_bias

    def train(self, X, y, epochs=1000, learning_rate=0.01, verbose=True):
        """Fit for ``epochs`` full-batch steps. Returns loss and one weight trace."""
        losses = []
        weights_history = []
        for epoch in range(epochs):
            prediction = self.forward(X)
            loss = float(np.mean((prediction - y) ** 2))
            losses.append(loss)
            weights_history.append(self.weights[0][0, 0])
            self.backward(X, y, learning_rate)
            if verbose and epoch % 100 == 0:
                print(
                    f"Epoch {epoch}, Loss: {loss:.6f}, "
                    f"Weight: {self.weights[0][0, 0]:.6f}"
                )
        return losses, weights_history

    def predict(self, X):
        """Run the forward pass."""
        return self.forward(X)


# 3. Demo --------------------------------------------------------------------
def _demo():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 2))
    y = np.tanh(X @ np.array([[0.8], [-0.4]]))
    model = MLP([2, 4, 1], seed=0)
    losses, _trace = model.train(X, y, epochs=200, learning_rate=0.05, verbose=False)
    print(f"loss {losses[0]:.4f} -> {losses[-1]:.4f}")


if __name__ == "__main__":
    _demo()
