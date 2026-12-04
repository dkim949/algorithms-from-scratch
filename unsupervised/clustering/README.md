# Clustering

No implementation is in this folder. The empty modules were removed. The [credit-card project](../../applied/credit_card_clustering/README.md) compares library clustering methods on a dataset. It is not a from-scratch K-means.

```mermaid
flowchart LR
  points[points] --> kmeans[K-means]
  points --> dbscan[DBSCAN]
  points --> hier[hierarchical]
```

Status: **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| K-means | — | planned | Alternate assignment and mean updates from a seeded start. |
| DBSCAN | — | planned | Grow a cluster from a dense neighborhood. |
| Hierarchical clustering | — | planned | Merge the closest pair until one tree remains. |

## How to read this folder

Write K-means first. DBSCAN and hierarchical clustering answer different questions (density, and a tree of merges) and should not be the first file.

## Prerequisites

NumPy. [Distance in a scaled space](../../foundations/basics/normalization.ipynb) matters: an unscaled column dominates Euclidean distance.
