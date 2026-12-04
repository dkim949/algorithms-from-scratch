# Foundations

Tools the later models assume: a metric, a probability calculation, a loop, and an optimization picture.

```mermaid
flowchart LR
  basics --> probability
  basics --> optimization
  data_manipulation --> optimization
  probability --> stats[statistics_and_eval]
```

Linear algebra does not have a folder yet. Add `foundations/linear_algebra/` with the first note on vectors, projections, or a matrix derivative. Until then it stays planned here, not as an empty directory.

Status: **done** = file is in the tree; **outline** = notes only; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Basics | [basics](basics/README.md) | done | Precision-recall and feature scaling. |
| Probability | [probability](probability/README.md) | done | Conditional probability and expectation. |
| Data manipulation | [data_manipulation](data_manipulation/README.md) | done | Lists, sorting, and the cost of a loop. |
| Optimization | [optimization](optimization/README.md) | done | Convexity, gradient descent, linear programming. |
| Linear algebra | — | planned | Vectors, projections, and matrix derivatives used by least squares. |
| Loss functions | — | planned | Compare squared error, absolute error, and log loss on one picture. |

## How to read this folder

1. [Classification metrics](basics/classification_metrics.ipynb), then [normalization](basics/normalization.ipynb).
2. [Probability and statistics](probability/probability_and_statistics.ipynb).
3. [Sorting](data_manipulation/sorting.ipynb) if you want the algorithm practice.
4. [Convexity](optimization/01_convexity_smoothness.ipynb), then [gradient descent](optimization/03_gradient_descent.ipynb), then [linear programming](optimization/04_linear_programming.ipynb).

## Prerequisites

Python, NumPy, and Matplotlib. The root environment is described in the [repository README](../README.md).
