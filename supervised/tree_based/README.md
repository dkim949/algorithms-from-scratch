# Tree-based models

A classification tree that splits one feature at a time, scored by Gini impurity.

```mermaid
flowchart TD
  root[root] --> left[left: x_j less or equal t]
  root --> right[right: x_j greater than t]
  left --> leaf[majority class]
  right --> leaf
```

A greedy split is kept only when impurity falls. On XOR, every first cut stays at the parent impurity, so the root never splits. That is a property of the criterion, not a bug in the recursion.

Status: **done** = file is in the tree; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| CART classifier | [decision_tree.py](decision_tree.py) | done | Grow a binary tree. `TinyDecisionTree` is the same class with depth 1. |
| Decision tree notebook | [decision_tree.ipynb](decision_tree.ipynb) | done | Develop a depth-1 stump inside the notebook. It does not import the module. |
| Random forest | — | planned | Average several trees grown on bootstrap rows and random feature subsets. |
| Gradient boosting | — | planned | Fit the next tree to the residual of the current sum. |

## How to read this folder

1. The notebook, for the stump and the Gini formula.
2. `decision_tree.py`, for the recursive tree.
3. `python supervised/tree_based/decision_tree.py` from the repository root prints the stump's example predictions.

## Prerequisites

NumPy. The notebook also imports pandas, Matplotlib, and scikit-learn datasets. Pytest covers the stump example and a depth-2 separation.
