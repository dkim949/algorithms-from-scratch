# Linear models

A line fit two ways. Both modules standardize columns with NumPy, then add an intercept of ones. Gradient descent starts from a seeded normal draw. The normal equation solves the same scaled system with `numpy.linalg.solve`.

```mermaid
flowchart LR
  X[features] --> scale[standardize]
  scale --> gd[gradient descent]
  scale --> ne[normal equation]
  gd --> yhat[prediction]
  ne --> yhat
```

Status: **done** = file is in the tree; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Gradient descent | [linear_regression_gradient_descent.py](linear_regression_gradient_descent.py) | done | Walk downhill on mean squared error from a seeded start. |
| Normal equation | [linear_regression_normal_equation.py](linear_regression_normal_equation.py) | done | Solve the scaled least-squares system in one step. |
| Comparison notebook | [linear_regression.ipynb](linear_regression.ipynb) | done | Fit both modules on one cloud of points. Run it from this folder. |
| Logistic regression | — | planned | Classify with log loss and a sigmoid. |
| Ridge and lasso | — | planned | Add an L2 or L1 penalty to the same loss. |
| Elastic net | — | planned | Mix the two penalties. |
| Polynomial regression | — | planned | Expand features, then fit the same line in that space. |

## How to read this folder

1. The gradient-descent module.
2. The normal-equation module.
3. The notebook, from this directory, so the imports resolve.

## Prerequisites

[Gradient descent](../../foundations/optimization/03_gradient_descent.ipynb). The notebook also imports scikit-learn to draw a regression sample and for an unfinished in-notebook exercise class. The two `.py` modules do not import it. Pytest checks that the two fits agree.
