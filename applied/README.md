# Applied

A dataset or an API, not a new algorithm. These used to sit under `projects/` and `labs/twelve_data`. They are grouped here so `labs/` stays library practice.

```mermaid
flowchart LR
  epl[match results] --> poisson[Poisson goals]
  cards[card spending] --> clusters[library clustering]
  prices[market API] --> table[a price table]
```

Status: **done** = file is in the tree; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Premier League | [epl](epl/README.md) | done | Explore match results and estimate goals. |
| Credit-card clustering | [credit_card_clustering](credit_card_clustering/README.md) | done | Compare library clusterers on cardholder activity. The CSV is not in git. |
| Twelve Data | [twelve_data](twelve_data/README.md) | done | Pull a price series from the Twelve Data API. |
| Hugging Face datasets | [hf_columnar](hf_columnar/README.md) | done | Check the same Parquet scan and reporting join in pandas, Polars, PyArrow and DuckDB. Start offline with Python 3.11. |
| Kaggle Atlas | [kaggle-atlas](kaggle-atlas/README.md) | done | Audit 39 project records and replay synthetic checks for late revisions, forecasting and transfer. |
| Anomaly detection | — | planned | Flag unusual rows in a table you already understand. |
| Time series forecast | — | planned | A baseline forecast on a series, after the EPL goals model. |
| Predictive modeling | — | planned | One held-out metric on a public table. |
| Interactive visualization | — | planned | A small app that only displays a result you can recompute. |
| Deep learning project | — | planned | A dataset project that uses a model from `supervised/`, not a new architecture. |

## How to read this folder

1. [EPL](epl/README.md) if you want a finished table and two apps.
2. [Credit cards](credit_card_clustering/README.md) if you want clustering on real columns. Bring the CSV.
3. [Twelve Data](twelve_data/README.md) if you want an API key and a price plot.

## Prerequisites

The root environment for EPL and the credit-card notebook, plus the extra packages named in each README. Twelve Data needs an API key that you do not commit.
