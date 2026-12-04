# Credit card customer clustering

Compare K-means, DBSCAN, OPTICS, hierarchical clustering, and Gaussian mixtures using principal components of credit card activity. The [notebook](clustering.ipynb) visualizes the groups and summarizes customer behavior.

```mermaid
flowchart LR
  csv[cardholder CSV] --> pca[principal components]
  pca --> methods[K-means, DBSCAN, OPTICS, hierarchical, GMM]
```

| Topic | File | Status | Idea |
|---|---|---|---|
| Clustering notebook | [clustering.ipynb](clustering.ipynb) | done | Compare library clusterers on spending features. |

## How to read this folder

Open the notebook after you place the CSV. From-scratch clustering is planned in [unsupervised/clustering](../../unsupervised/clustering/README.md) and is not this notebook.

## Prerequisites

The root environment and a local `data/credit_card/cc_general.csv`. That file is not in git.

## Data and environment

Use the [root Python environment](../../README.md). Supply the credit card customer dataset at `applied/credit_card_clustering/data/credit_card/cc_general.csv`. The notebook expects a `CUST_ID` column and numerical spending and activity features such as `BALANCE` and `PURCHASES`.

## Run

From the repository root, start Jupyter in the project directory.

```sh
cd applied/credit_card_clustering
jupyter lab clustering.ipynb
```

In the DBSCAN section, the labels are stored in `cluster_dbscan`. Skip the exploratory `X.groupby("cluster")` cell when running from a fresh kernel.
