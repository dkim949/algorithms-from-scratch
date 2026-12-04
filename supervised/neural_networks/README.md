# Neural networks

Each family has a folder so a convolutional net, a recurrent net, and a transformer are not one long list.

```mermaid
flowchart LR
  mlp --> cnn
  mlp --> rnn
  rnn --> transformer
```

Status: **done** = file is in the tree; **outline** = notes only; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Multilayer perceptron | [mlp](mlp/README.md) | done | Forward pass, backprop, and a tanh hidden layer in NumPy. |
| Convolutional nets | [cnn](cnn/README.md) | done | A notebook comparing NumPy operations with Keras layers. |
| Recurrent nets | [rnn](rnn/README.md) | done | RNN and LSTM notebooks, plus GRU and sequence-to-sequence outlines. |
| Transformer | [transformer](transformer/README.md) | done | Scaled dot-product and multi-head attention, plus a causal mask. |

## How to read this folder

1. [MLP](mlp/README.md).
2. [CNN](cnn/README.md) if you want spatial structure.
3. [RNN](rnn/README.md), then the [transformer block](transformer/README.md). A small GPT is [llm/internals](../../llm/internals/README.md), not a fifth family in this folder.

## Prerequisites

The [linear model](../linear_models/README.md) and [gradient descent](../../foundations/optimization/03_gradient_descent.ipynb). The CNN notebook needs a Keras environment. The [llm](../../llm/README.md) track wants Python 3.11, not the root 3.8 pin.
