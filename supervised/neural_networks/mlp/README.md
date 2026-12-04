# Multilayer perceptron

A small feedforward net in NumPy: He initialization, tanh hidden units, squared error, and a hand-written backward pass.

```mermaid
flowchart LR
  x[input] --> h1[hidden tanh]
  h1 --> h2[hidden tanh]
  h2 --> yhat[output]
  yhat --> loss[squared error]
  loss --> back[backward pass]
```

Status: **done** = file is in the tree.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| MLP module | [multi_layer_perceptron.py](multi_layer_perceptron.py) | done | `train` and `predict` for a stack of tanh layers. |
| MLP notebook | [multi_layer_perceptron.ipynb](multi_layer_perceptron.ipynb) | done | Walk the shapes, then call the `MLP` class in this folder. |

## How to read this folder

1. The notebook, from this directory.
2. The module, especially `forward` and `backward`.

The module draws initial weights with the global NumPy random generator. A caller that needs a repeatable run sets `numpy.random.seed` before constructing `MLP`. Pytest checks that training loss falls on a bounded target.

## Prerequisites

NumPy. [Linear regression](../../linear_models/README.md) is the one-layer version of the same idea.
