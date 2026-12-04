# Convolutional networks

A notebook that lines NumPy tensor operations up next to Keras layers. An empty `cnn.py` and an empty U-Net notebook were removed.

```mermaid
flowchart LR
  image[image] --> conv[convolution]
  conv --> pool[pool]
  pool --> dense[dense layer]
```

Status: **done** = file is in the tree; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| CNN notebook | [cnn.ipynb](cnn.ipynb) | done | Compare a NumPy convolution step with a Keras layer. |
| CNN module | — | planned | `fit` / `predict` for a tiny conv net, without Keras. |
| U-Net | — | planned | A skip-connection segmenter, after the classifier is real. |

## How to read this folder

Read the notebook after the [MLP](../mlp/README.md). Saved outputs that contained a local machine path were removed.

## Prerequisites

NumPy. The Keras cells need TensorFlow. The [ResNet lab](../../../labs/keras/README.md) is the library version of a much larger conv net.
