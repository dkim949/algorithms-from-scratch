# Supervised learning

Predict a number or a class. Each family has its own folder. Library tutorials are not in this tree; they live in [labs](../labs/README.md).

```mermaid
flowchart TD
  linear[linear models] --> trees[trees]
  linear --> svm[SVM]
  linear --> nets[neural networks]
  nets --> mlp
  nets --> cnn
  nets --> rnn
  nets --> transformer
```

Status: **done** = file is in the tree; **outline** = notes only; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Linear models | [linear_models](linear_models/README.md) | done | Squared-error line by gradient descent and by the normal equation. |
| Trees | [tree_based](tree_based/README.md) | done | A Gini CART classifier, plus a notebook that builds a depth-1 stump. |
| SVM | [svm](svm/README.md) | done | A notebook that implements an SVM update. |
| Neural networks | [neural_networks](neural_networks/README.md) | done | MLP, CNN, recurrent nets, and a transformer block. A small GPT is under [llm/model_from_scratch](../llm/model_from_scratch/README.md). |

## How to read this folder

1. [Linear regression](linear_models/README.md), after [gradient descent](../foundations/optimization/03_gradient_descent.ipynb).
2. [Decision tree](tree_based/README.md).
3. [SVM](svm/svm.ipynb).
4. [Multilayer perceptron](neural_networks/mlp/README.md), then the recurrent and attention outlines if you are heading toward the GPT track.

## Prerequisites

[Foundations](../foundations/README.md). NumPy. Some notebooks also import scikit-learn for a check or a dataset.
