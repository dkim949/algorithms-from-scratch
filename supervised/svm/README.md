# Support vector machines

One notebook implements an SVM update. A second, empty file was removed.

```mermaid
flowchart LR
  points[labeled points] --> margin[a maximum margin]
  margin --> update[an update when a point falls inside]
```

Status: **done** = file is in the tree; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| SVM | [svm.ipynb](svm.ipynb) | done | Implement an SVM update and watch the boundary. |
| SVM module | — | planned | The same update as an importable `fit` / `predict` class. |

## How to read this folder

Read `svm.ipynb` after linear classification makes sense. The hinge loss is the new piece.

## Prerequisites

NumPy and Matplotlib. [Linear models](../linear_models/README.md) help, but the geometry is different: the loss cares about the margin, not the squared residual.
