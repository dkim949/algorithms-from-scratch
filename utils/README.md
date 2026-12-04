# Utilities

Shared helpers. Algorithms stay in their own folders so a model can be read without this package.

```mermaid
flowchart LR
  csv[sample CSV] --> loader[data_loader]
  frame[a table] --> prep[one-hot encoding]
```

Status: **done** = file is in the tree; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Data loader | [data_loader.py](data_loader.py) | done | Load the housing or iris table. The paths inside the file point at `datasets/`, while the tracked samples are in `data/`. |
| Preprocessing | [data_preprocessing.py](data_preprocessing.py) | done | One-hot encoding, including a sparse COO form. `scale_features` and `normalize` are still `pass`. |
| Evaluation metrics | — | planned | Precision, recall, and a confusion matrix shared by classifiers. |
| Visualization | — | planned | One plotting helper. Most notebooks should keep their own plots. |

## How to read this folder

Open a file only when an exercise imports it. New model code should not start here.

## Prerequisites

pandas, and polars for `load_data_polars`. Neither is required by the pytest job.
