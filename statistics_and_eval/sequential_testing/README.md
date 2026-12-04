# Sequential testing

Peeking at a result and stopping when it looks good inflates the error rate. This folder is for tests that allow that peek. No files yet.

```mermaid
flowchart LR
  batch[a new batch] --> spend[alpha already spent]
  spend --> stop[stop or continue]
```

Status: **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Fixed horizon versus peeking | — | planned | Show the error rate when you stop at the first significant look. |
| Alpha spending | — | planned | Spend a predeclared slice of the error budget at each look. |
| Always-valid p-values | — | planned | A p-value that stays valid no matter when you stop. |

## How to read this folder

The peeking simulation first. It is the reason the other two exist. Then alpha spending. Then an always-valid p-value, as a different contract with the same goal.

## Prerequisites

[Hypothesis tests](../hypothesis_testing/README.md). Comfort with a running product of likelihood ratios is useful for the third note and is not required for the first.
