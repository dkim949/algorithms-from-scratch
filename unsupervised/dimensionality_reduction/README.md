# Dimensionality reduction

No implementation is in this folder. The empty modules were removed.

```mermaid
flowchart LR
  X[high-dimensional rows] --> pca[PCA]
  X --> tsne[t-SNE]
  pca --> plot[a 2D picture]
  tsne --> plot
```

Status: **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| PCA | — | planned | Project onto the directions of largest variance. |
| t-SNE | — | planned | Place neighbors close in 2D. A picture, not a feature transform for a later model. |

## How to read this folder

PCA first. It is a linear algebra fact. t-SNE second, and only as a view.

## Prerequisites

NumPy. The planned linear-algebra notes in [foundations](../../foundations/README.md) are the right background. They are not written yet.
