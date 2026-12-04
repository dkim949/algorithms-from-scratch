# Resampling

Estimate a sampling distribution by reusing the rows you have. No files yet.

```mermaid
flowchart LR
  sample[one sample] --> boot[bootstrap draws]
  boot --> interval[an interval]
  sample --> perm[label shuffles]
  perm --> pvalue[a permutation p-value]
```

Status: **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Bootstrap | — | planned | Resample rows with replacement and read off a percentile interval. |
| Permutation test | — | planned | Shuffle a label to build the null of "no association". |
| Cross-validation | — | planned | Hold out folds. Treat the fold scores as a sample, not as one magic number. |

## How to read this folder

Bootstrap, then permutation, then cross-validation. The bootstrap returns in [LLM eval](../llm_eval/README.md) as a paired interval on a metric difference.

## Prerequisites

[Expected value](../../foundations/probability/README.md). A seeded `numpy.random.Generator`.
