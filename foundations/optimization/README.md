# Optimization

Pictures of the loss surface, then a method that walks on it, then a constrained problem.

```mermaid
flowchart LR
  convex[convexity] --> descent[gradient descent]
  descent --> lp[linear programming]
  loss[loss functions] -.-> descent
```

The loss-function notebook was an empty file and was removed. It is planned, not numbered back into the folder until it has content. The numbering therefore jumps from 01 to 03.

Status: **done** = file is in the tree; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Convexity and smoothness | [01_convexity_smoothness.ipynb](01_convexity_smoothness.ipynb) | done | See when a local move is a global improvement. |
| Loss functions | — | planned | Compare squared error, absolute error, and log loss. |
| Gradient descent | [03_gradient_descent.ipynb](03_gradient_descent.ipynb) | done | Watch the learning rate change the path. |
| Linear programming | [04_linear_programming.ipynb](04_linear_programming.ipynb) | done | Solve a small constrained linear problem. |

## How to read this folder

1. Convexity and smoothness.
2. Gradient descent.
3. Linear programming.
4. Then the [NumPy linear regression](../../supervised/linear_models/README.md), which is the same descent with a squared-error loss.

## Prerequisites

[Basics](../basics/README.md), especially scaling. Matplotlib for the plots.
