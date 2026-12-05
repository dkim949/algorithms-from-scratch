# Algorithms from Scratch

Study machine learning by reading small Python implementations, then compare them with a library or a real dataset.

The format for a new exercise is in [CONTRIBUTING.md](CONTRIBUTING.md). Copy [templates/module_template.py](templates/module_template.py) or [templates/notebook_template.ipynb](templates/notebook_template.ipynb).

## Map

```mermaid
flowchart TD
  foundations --> supervised
  foundations --> unsupervised
  foundations --> reinforcement
  foundations --> stats[statistics_and_eval]
  supervised --> llm
  stats --> llm
  llm --> scratch[model_from_scratch]
  llm --> serve[inference_and_serving]
  llm --> agents[agents_and_tools]
  labs --> gpu[GPU literacy]
```

Applied work sits beside this path. It uses a dataset or an API and does not introduce a new algorithm. See [applied](applied/README.md).

## Start here

1. Visualize how the learning rate changes the path of [gradient descent](foundations/optimization/03_gradient_descent.ipynb).
2. Read the [gradient-descent implementation](supervised/linear_models/linear_regression_gradient_descent.py), then compare it with the normal equation in the [linear regression notebook](supervised/linear_models/linear_regression.ipynb). Run the notebook from `supervised/linear_models/` so it can import both modules.
3. Compare a [NumPy multilayer perceptron](supervised/neural_networks/mlp/multi_layer_perceptron.py) with [PyTorch tensors and autograd](labs/pytorch/notebooks/01_tensor_basics.ipynb). The PyTorch lab has its own environment.

## Learning index

In the folder tables, **done** means the exercise file is in the tree, **outline** means notes without an implementation, and **planned** means the idea is listed and not written. Done does not mean the tests re-ran that notebook. GitHub Actions runs the pytest suite on Python 3.11.

| Area | Read first | What you will do |
|---|---|---|
| Foundations | [foundations](foundations/README.md) | Metrics, probability, sorting, convexity, gradient descent, linear programming. |
| Supervised | [supervised](supervised/README.md) | Linear models, trees, an SVM notebook, and neural nets by family. A small GPT is not in this tree. |
| LLM | [llm](llm/README.md) | Build the model, run a pretrained model, or build with a model. |
| Unsupervised | [unsupervised](unsupervised/README.md) | LDA, LSI, clustering, PCA, and exact t-SNE. |
| Statistics, eval, causal inference | [statistics_and_eval](statistics_and_eval/README.md) | DiD, synthetic control, IPW, IV, regression discontinuity, and double ML. Resampling and sequential tests are still planned. |
| Reinforcement | [reinforcement](reinforcement/README.md) | Tabular Q-learning. A deep Q-network is still planned. |
| Library labs | [labs](labs/README.md) | PyTorch, Keras, statsmodels, and scikit-learn NLP. |
| Applied | [applied](applied/README.md) | Premier League results, credit-card clustering, and a market-data notebook. |

## Roadmap

### LLM from scratch

The map is [llm](llm/README.md). [model_from_scratch](llm/model_from_scratch/README.md) is where you implement BPE, RoPE with a KV cache, a minimal GPT, LoRA, and int8 arithmetic. Attention is already the [transformer module](supervised/neural_networks/transformer/attention.py). [inference_and_serving](llm/inference_and_serving/README.md) runs a pretrained model, including an already-quantized file. [agents_and_tools](llm/agents_and_tools/README.md) is tool use, retrieval, and an eval harness. How to score a model is also planned in [statistics_and_eval/llm_eval](statistics_and_eval/llm_eval/README.md).

### Statistics, evaluation, and causal inference

[statistics_and_eval](statistics_and_eval/README.md) is where uncertainty and claims about effects will live. Implemented contrasts are in [statistics_and_eval/causal](statistics_and_eval/causal/README.md). Resampling, hypothesis tests, and sequential tests are still planned, then LLM evaluation. Probability practice that is already written stays in [foundations/probability](foundations/probability/README.md).

### GPU literacy

Start with [tensor basics](labs/pytorch/notebooks/01_tensor_basics.ipynb), then the [CUDA polynomial fit](labs/pytorch/notebooks/cuda_polynomial_fit.ipynb) and the [GPU check](labs/pytorch/notebooks/gpu_check.ipynb). The GPU notebook expects a CUDA device. Saved outputs that contained a local machine path were removed.

## Environment and data

The original exercises use [Python 3.8.10](.python-version) and the [pinned root dependencies](requirements.txt). Python 3.8 is end of life. Those pins stay so the older notebooks keep a known set of packages. New tests run on Python 3.11 with [requirements-dev.txt](requirements-dev.txt). GitHub Actions runs `pytest` on that file.

From the repository root on macOS or Linux, for the original notebooks:

```sh
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

For the tests:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest
```

Shared sample CSVs are in [data/](data/). They are tracked on purpose. Other CSV dumps stay ignored. Each project guide gives the working directory and the dataset. The PyTorch and NLP labs each use a separate Python 3.11 environment.

Clear notebook outputs before committing. [CONTRIBUTING.md](CONTRIBUTING.md) has the `nbstripout` command, and [pyproject.toml](pyproject.toml) holds the strip settings. The classification-metrics notebook no longer stores a local username in its outputs, and it no longer points at a Windows font file.

## Adding an exercise

Follow [CONTRIBUTING.md](CONTRIBUTING.md). Keep an implementation beside the notebook that imports it. Put framework tutorials in `labs/` and dataset or API applications in `applied/`. Use `snake_case` filenames and number lessons when they have a reading order. Keep empty files out of the tree and record the idea in the folder README.

## License

This repository is under the [MIT license](LICENSE), copyright dkim949. The [NLP lab](labs/nlp/LICENSE) keeps its own MIT notice. The [BBC dataset notice](unsupervised/bbc/README.TXT) describes attribution for the topic-modeling corpus.
