# PyTorch practice

Start with the [tensor and autograd notebook](notebooks/torch_tutorial_01_basics.ipynb), then try [model building](notebooks/torch_tutorial_02_build_models.ipynb) and [RNNs](notebooks/torch_tutorial_03_RNN.ipynb). Use a separate Python 3.11 virtual environment for these exercises:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision numpy matplotlib seaborn jupyterlab
jupyter lab notebooks
```

Start with the tensor/autograd or model-definition cells; they do not need a dataset or GPU. FashionMNIST and CIFAR10 exercises download their data. The RNN and older exploratory notebooks may require additional datasets or dependencies.

Imported from [torch_tutorial](https://github.com/dkim949/torch_tutorial), including its `dev` branch work. Original environment files are retained for reference.

## Original setup notes

# Instructions:

- For conda virtual environment setup: ```conda env create -f environment.yaml```
- Installation using requirements.txt: ```pip install -r requirements.txt```
- For torch installation: ```pip3 install torch torchvision torchaudio```