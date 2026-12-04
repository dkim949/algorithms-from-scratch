# Probability

One notebook for conditional probability and expected value. Evaluation and causal inference have their own top-level folder, because those topics are about claims, not about this introduction.

```mermaid
flowchart LR
  events[events] --> conditional[conditional probability]
  conditional --> expectation[expected value]
  expectation --> stats[statistics_and_eval]
```

Status: **done** = file is in the tree.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Probability and statistics | [probability_and_statistics.ipynb](probability_and_statistics.ipynb) | done | Compute a conditional probability and an expectation by hand. |

## How to read this folder

Read the notebook once, then use it as a reference when a later model talks about a random draw.

## Prerequisites

[Basics](../basics/README.md). Arithmetic is enough for the first pass.
