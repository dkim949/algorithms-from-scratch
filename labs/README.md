# Labs

Library practice. These folders are not from-scratch algorithms. Each lab that needs packages beyond the root file says so.

```mermaid
flowchart LR
  pytorch[PyTorch] --> gpu[GPU notebooks]
  keras[Keras ResNet]
  stats[statsmodels GLMs]
  nlp[scikit-learn NLP]
  local[local LLM]
  harness[agent loop]
```

Market data pulled from an API is not a lab. It is in [applied/twelve_data](../applied/twelve_data/README.md).

Status: **done** = file is in the tree; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| PyTorch | [pytorch](pytorch/README.md) | done | Tensors, a training loop, and a few models. Separate Python 3.11 environment. |
| Keras | [keras](keras/README.md) | done | ResNet50 on CIFAR-10. |
| statsmodels | [statsmodels](statsmodels/README.md) | done | Logistic and Poisson GLMs on generated tables. |
| NLP | [nlp](nlp/README.md) | done | TF-IDF and multinomial Naive Bayes on 20 Newsgroups. Own MIT notice. |
| Local LLM | [local_llm](local_llm/README.md) | planned | Run a model on a Mac and measure a few-shot change. |
| Agent harness | [agent_harness](agent_harness/README.md) | planned | A tool loop with a step limit and a transcript. |

## How to read this folder

1. [PyTorch tensors](pytorch/notebooks/01_tensor_basics.ipynb), after the [NumPy MLP](../supervised/neural_networks/mlp/README.md).
2. The lab that matches the library you are using. Do not treat a lab notebook as the from-scratch version of that model.

## Prerequisites

The lab's own README. PyTorch and NLP do not use the root Python 3.8 environment.
