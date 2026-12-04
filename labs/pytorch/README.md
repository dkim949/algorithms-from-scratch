# PyTorch practice

Learn how tensors, gradients and layers fit together in PyTorch. The three numbered notebooks progress from tensor operations to image and sequence classification.

```mermaid
flowchart LR
  tensors[01 tensors] --> models[02 models]
  models --> rnn[03 names RNN]
  tensors --> cuda[CUDA polynomial]
  tensors --> gpu[GPU check]
```

| Topic | File | Status | Idea |
|---|---|---|---|
| Tensors | [notebooks/01_tensor_basics.ipynb](notebooks/01_tensor_basics.ipynb) | done | Operations, autograd, and a training loop. |
| Models | [notebooks/02_build_models.ipynb](notebooks/02_build_models.ipynb) | done | An `nn.Module`, then a CNN. |
| Names RNN | [notebooks/03_rnn.ipynb](notebooks/03_rnn.ipynb) | done | Predict the language of a surname. |
| CUDA fit | [notebooks/cuda_polynomial_fit.ipynb](notebooks/cuda_polynomial_fit.ipynb) | done | Fit a polynomial with CUDA tensors. |
| Dense nets | [notebooks/dense_neural_networks.ipynb](notebooks/dense_neural_networks.ipynb) | done | A dense net written with NumPy, in this lab. |
| GPU check | [notebooks/gpu_check.ipynb](notebooks/gpu_check.ipynb) | done | A matrix workload and a short YOLO run. Needs CUDA. |
| Graph nets | [notebooks/graph_neural_networks.ipynb](notebooks/graph_neural_networks.ipynb) | done | Link prediction on Cora. Needs extra libraries. |
| Softmax regression | [notebooks/softmax_regression.ipynb](notebooks/softmax_regression.ipynb) | done | Softmax regression on MNIST. |

## How to read this folder

1. `01_tensor_basics.ipynb`
2. `02_build_models.ipynb`
3. `03_rnn.ipynb`
4. The CUDA and GPU notebooks only when a GPU is available.

## Prerequisites

A separate Python 3.11 environment, not the root 3.8 pin. Saved outputs that contained a local path were removed from the tensor, GPU, and graph notebooks.

## Environment

From the repository root, create a Python 3.11 environment for this lab.

```sh
cd labs/pytorch
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision numpy pandas matplotlib seaborn jupyterlab
```

## Data and exercises

| Notebook | Exercise | Data or hardware |
|---|---|---|
| [01 · Tensors and autograd](notebooks/01_tensor_basics.ipynb) | Inspect tensor operations, gradients and a training loop. | Tensor and autograd cells work on CPU. The dataset cells download FashionMNIST. The model-saving example downloads VGG16 weights. |
| [02 · Build models](notebooks/02_build_models.ipynb) | Define a model with `nn.Module`, then train a CNN. | Model-definition cells use sample tensors. Training downloads CIFAR-10. |
| [03 · Character-level RNN](notebooks/03_rnn.ipynb) | Predict the language of a surname. | Place the names files from the PyTorch tutorial under `notebooks/data/names/`, one language per text file. |

Additional exercises have their own prerequisites. The [Cora graph exercise](notebooks/graph_neural_networks.ipynb) uses DGL, PyTorch Geometric and scikit-learn. The [GPU check](notebooks/gpu_check.ipynb) runs a matrix workload and a YOLOv8n training session with Ultralytics, COCO8 and CUDA device 0. Its monitoring cell opens a Windows console for `nvidia-smi`.

## Run

From `labs/pytorch/` with the environment active, start JupyterLab and open the first numbered notebook.

```sh
jupyter lab notebooks
```

The PyTorch tutorials come from [torch_tutorial](https://github.com/dkim949/torch_tutorial), including work from its `dev` branch. The [Conda export](environment.yaml) and [Jupyter requirements](requirements.txt) record that project's original environment.
