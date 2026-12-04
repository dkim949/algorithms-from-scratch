# Algorithms from Scratch

Study machine learning through Python implementations, framework exercises, and projects with real datasets.

## Start here

1. Visualize how the learning rate changes the path of [gradient descent](foundations/optimization/03_gradient_descent.ipynb).
2. Read the [gradient-descent implementation](supervised/linear_models/linear_regression_gradient_descent.py), then compare it with the normal equation in the [linear regression notebook](supervised/linear_models/linear_regression.ipynb). Run the notebook from `supervised/linear_models/` so it can import both modules.
3. Compare a [NumPy multilayer perceptron](supervised/neural_networks/mlp/multi_layer_perceptron.py) with [PyTorch tensors and autograd](labs/pytorch/notebooks/01_tensor_basics.ipynb). The PyTorch lab has its own environment.

## Learning index

| Area | Examples | What you will do |
|---|---|---|
| Foundations | [Classification metrics](foundations/basics/classification_metrics.ipynb) · [Sorting](foundations/data_manipulation/sorting.ipynb) · [Linear programming](foundations/optimization/04_linear_programming.ipynb) | Plot a precision–recall curve, implement sorting algorithms, or solve a constrained optimization problem. |
| Supervised algorithms | [Decision trees](supervised/tree_based/decision_tree.ipynb) · [SVM](supervised/svm/svm.ipynb) · [CNN](supervised/neural_networks/cnn/cnn.ipynb) | Implement tree splits and an SVM update. The CNN exercise compares NumPy operations with Keras layers. |
| LLM from scratch (planned) | [GPT](supervised/neural_networks/gpt/) | Planned notebooks for a minimal GPT, byte-pair encoding, RoPE with a KV cache, token-by-token generation, and LoRA. |
| Unsupervised learning | [Latent Dirichlet allocation](unsupervised/latent_dirichlet_allocation.ipynb) · [Latent semantic indexing](unsupervised/latent_semantic_indexing.ipynb) | Inspect a Gibbs sampler in the LDA exercise. The LSI exercise uses scikit-learn TF-IDF and truncated SVD on the same BBC corpus. |
| Library labs | [PyTorch](labs/pytorch/README.md) · [NLP with scikit-learn](labs/nlp/README.md) · [GLMs with statsmodels](labs/statsmodels/README.md) · [ResNet with Keras](labs/keras/README.md) | Practice with a library. Each lab describes its environment and data. |
| Applied | [Premier League analysis and prediction](applied/epl/README.md) · [Credit card clustering](applied/credit_card_clustering/README.md) | Analyze match results with Streamlit or compare clustering methods on cardholder data. |

## Environment and data

The original exercises use [Python 3.8.10](.python-version) and the [pinned root dependencies](requirements.txt). From the repository root on macOS or Linux:

```sh
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Shared sample CSVs are in [data/](data/). Project guides give the working directory and dataset for each exercise. The PyTorch and NLP labs each use a separate Python 3.11 environment. Some older exercises need local adjustments, such as the Windows font path in the classification metrics notebook.

## Adding an exercise

Keep an implementation beside the notebook that imports it. Put framework tutorials in `labs/` and dataset-specific applications in `applied/`. Use `snake_case` filenames and number lessons when they have a reading order. Open each notebook with its learning goal and any data or environment it needs. Keep empty files and outlines out of the learning index.

## License

This repository is under the [MIT license](LICENSE), copyright dkim949. The [NLP lab](labs/nlp/LICENSE) keeps its own MIT notice. The [BBC dataset notice](unsupervised/bbc/README.TXT) describes attribution for the topic-modeling corpus.
