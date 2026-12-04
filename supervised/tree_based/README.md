# Tree-based models

A Gini split is kept only when impurity falls. XOR never splits at the root.

| Topic | File | Status | Idea |
|---|---|---|---|
| CART classifier | [decision_tree.py](decision_tree.py) | done | Recursive binary tree. `TinyDecisionTree` is depth 1. |
| Decision tree notebook | [decision_tree.ipynb](decision_tree.ipynb) | done | A depth-1 stump written in the notebook. It does not import the module. |
| Random forest | [random_forest.py](random_forest.py) | done | Bootstrap rows, a column subset, and a majority vote. |
| Gradient boosting | [gradient_boosting.py](gradient_boosting.py) | done | Regression trees fit to squared-error residuals. |
