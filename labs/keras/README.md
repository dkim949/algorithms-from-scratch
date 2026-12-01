# ResNet50 with Keras

Build a residual network for CIFAR-10, inspect its classification errors, and visualize intermediate feature maps in the [ResNet50 notebook](resnet.ipynb).

## Environment and data

Use a TensorFlow environment with JupyterLab, NumPy, Matplotlib, seaborn, and scikit-learn. The optional GPU diagnostics cell also imports PyTorch. The original notebook records Python 3.9.20 and TensorFlow 2.10.1.

Keras downloads CIFAR-10 the first time it is loaded. The training cell runs up to 30 epochs and writes `best_resnet50_cifar10.h5` in the notebook's working directory.

## Run

From the repository root, activate your TensorFlow environment and open the notebook.

```sh
cd labs/keras
jupyter lab resnet.ipynb
```
