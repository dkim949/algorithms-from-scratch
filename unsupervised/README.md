# Unsupervised learning

Structure without a prediction target. Clustering and dimensionality reduction are folders with roadmaps only. The topic-model notebooks stay in this directory, next to `bbc/`, because they tell the reader to run here and to unpack the corpus into a local `bbc/` folder.

```mermaid
flowchart TD
  corpus[BBC notice] --> lda[LDA]
  corpus --> lsi[LSI]
  clustering[clustering]
  dim[dimensionality reduction]
  embed[embeddings] -.-> lda
```

A separate `topic_models/` folder would force those notebooks to change their working directory. That move is not worth it.

Status: **done** = file is in the tree; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| LDA | [latent_dirichlet_allocation.ipynb](latent_dirichlet_allocation.ipynb) | done | A Gibbs sampler that assigns topics to words. |
| LSI | [latent_semantic_indexing.ipynb](latent_semantic_indexing.ipynb) | done | TF-IDF and truncated SVD, with scikit-learn, on the same corpus. |
| BBC notice | [bbc/README.TXT](bbc/README.TXT) | done | Attribution for the BBC topic-modeling corpus. The articles themselves are not in git. |
| Embeddings | — | planned | A small embedding you can inspect by nearest neighbor. The empty notebook was removed. |
| Clustering | [clustering](clustering/README.md) | planned | K-means, DBSCAN, and hierarchical clustering. |
| Dimensionality reduction | [dimensionality_reduction](dimensionality_reduction/README.md) | planned | PCA and t-SNE. |

## How to read this folder

1. The BBC notice, so the license of the articles is clear.
2. LDA, for a from-scratch sampler.
3. LSI, for the library baseline on the same text.
4. Clustering and dimensionality reduction when those modules exist.

## Prerequisites

NumPy. LDA and LSI ask for NLTK and requests, and for the BBC full text unpacked as described in each notebook. Saved outputs that contained a local path were removed.
