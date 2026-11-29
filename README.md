# Algorithms from Scratch

A collection of Python implementations and notebook exercises for studying machine learning, from algorithm mechanics to library-based practice.

## Start here

1. Review [gradient descent](optimization/optimization03_gradient_descent.ipynb) and [evaluation metrics](basics/clf_eval_metrics.ipynb). The metrics notebook references a Windows font; adjust its first cell if that font is unavailable.
2. Read the [gradient-descent linear regression implementation](supervised/linear_models/linear_regression_gradient_descent.py) and explore its [notebook](supervised/linear_models/linear_regression.ipynb). Run the notebook with its working directory set to `supervised/linear_models/` so its sibling imports resolve.
3. Compare the NumPy [multilayer perceptron implementation](supervised/neural_networks/multi_layer_perceptron.py) with the [PyTorch tensor and autograd tutorial](supervised/neural_networks/pytorch/notebooks/torch_tutorial_01_basics.ipynb).

## Explore

| Area | Starting points |
|---|---|
| Foundations | [Basics](basics/), [data manipulation](data_manipulation/), and [optimization](optimization/) |
| Direct implementations | [Linear models](supervised/linear_models/), [decision trees](supervised/tree_based/decision_tree.py), [neural networks](supervised/neural_networks/multi_layer_perceptron.py), and [k-means](unsupervised/clustering/k_means.py). Some use libraries for supporting operations. |
| Framework and library practice | [PyTorch tutorials](supervised/neural_networks/pytorch/README.md) and [TF-IDF / Naive Bayes NLP lab](supervised/nlp/README.md) using scikit-learn |
| Other topics | [SVMs](supervised/svm/), [clustering](unsupervised/clustering/), other [unsupervised learning](unsupervised/), [reinforcement learning](reinforcement/), and [applied notebooks](notebooks/) |

## Setup and data

The root [requirements.txt](requirements.txt) lists pinned packages for the original exercises; [.python-version](.python-version) specifies Python 3.8.10. From the repository root, a starting setup is:

```sh
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

The activation command above is for macOS/Linux. Some notebooks need additional dependencies or data; sample CSVs are in [data/](data/).

- **PyTorch:** Use the [separate Python 3.11 setup](supervised/neural_networks/pytorch/README.md), and also install `pandas` in that environment: the first tutorial imports it, but the linked install command omits it. Tensor, autograd, and model-definition cells can be explored without a GPU or dataset, but sequential execution reaches FashionMNIST download cells before autograd; CIFAR10 cells also download data. A later cell requests pretrained VGG16 weights. Some older notebooks contain CUDA-specific cells or require other data and dependencies.
- **NLP:** Use the [separate Python 3.11 environment and pip requirements](supervised/nlp/README.md). The news-classification pipeline fetches 20 Newsgroups if it is not cached locally.

The setup commands and exercise execution have not been verified as part of this README update.

## License

The NLP lab retains its [MIT license](supervised/nlp/LICENSE). Check the applicable terms for other material; this does not establish a repository-wide license.
