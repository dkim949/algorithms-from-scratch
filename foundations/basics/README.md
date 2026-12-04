# Basics

Two calculations that show up before any model: a curve of precision against recall, and putting features on a common scale.

```mermaid
flowchart LR
  scores[scores and labels] --> pr[precision and recall]
  columns[feature columns] --> scale[center and scale]
```

Status: **done** = file is in the tree; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Classification metrics | [classification_metrics.ipynb](classification_metrics.ipynb) | done | Sort scores and trace precision and recall as the threshold moves. |
| Normalization | [normalization.ipynb](normalization.ipynb) | done | Compare ways to put columns on a common scale. |

## How to read this folder

1. Classification metrics.
2. Normalization, before gradient descent on raw features.

## Prerequisites

NumPy and Matplotlib. The metrics notebook's first cell sets a Windows font path. Point it at a font on your machine. Saved outputs that contained a local username were removed.
