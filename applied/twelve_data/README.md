# Twelve Data

One notebook requests stock prices from the Twelve Data API and plots them. This is an API client, not an algorithm, which is why it sits under `applied/` rather than `labs/`.

```mermaid
flowchart LR
  key[API key] --> request[price request]
  request --> frame[a table]
  frame --> plot[a line chart]
```

Status: **done** = file is in the tree.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Stock prices | [stock_prices.ipynb](stock_prices.ipynb) | done | Request a series and plot it. |

## How to read this folder

Open the notebook. Keep the API key out of the file and out of git.

## Prerequisites

The root environment, plus whatever HTTP client the notebook imports. A Twelve Data key.
