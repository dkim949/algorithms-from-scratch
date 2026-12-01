# PyTorch practice

Learn how tensors, gradients and layers fit together in PyTorch. The three numbered notebooks progress from tensor operations to image and sequence classification.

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
