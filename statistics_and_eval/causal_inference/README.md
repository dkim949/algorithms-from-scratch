# Causal inference

A contrast is causal when the comparison identifies a potential-outcome difference, not when the model is flexible. No files yet.

```mermaid
flowchart LR
  treat[treatment] --> outcome[outcome]
  confound[a common cause] --> treat
  confound --> outcome
  random[randomization] -.-> treat
```

Status: **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Potential outcomes | — | planned | Write Y(1) and Y(0). The observed row shows only one of them. |
| Randomized experiment | — | planned | Estimate an average treatment effect and a randomization interval. |
| Difference in differences | — | planned | Subtract a before/after change from a comparison group's change. State the parallel-trends assumption. |
| Instrumental variables | — | planned | A nudge that moves treatment and does not otherwise move the outcome. A sketch, not a packaged estimator. |

## How to read this folder

Potential outcomes, then a randomized experiment, then difference in differences, then instrumental variables. Do not start with a library model.

## Prerequisites

[Hypothesis tests](../hypothesis_testing/README.md) for the experiment. The observational sketches need a written assumption next to the estimator. [Linear regression](../../supervised/linear_models/README.md) is the fitting tool, not the identification argument.
