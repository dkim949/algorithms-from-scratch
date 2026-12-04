# Regression with statsmodels

Fit two regression models with the statsmodels formula API. Use [logistic regression](glm_logistic_regression.ipynb) to estimate the probability of customer churn and [Poisson regression](glm_poisson_regression.ipynb) to model daily click counts. Both notebooks generate their own data.

```mermaid
flowchart LR
  churn[churn rows] --> logit[logistic GLM]
  clicks[click counts] --> poisson[Poisson GLM]
```

| Topic | File | Status | Idea |
|---|---|---|---|
| Logistic GLM | [glm_logistic_regression.ipynb](glm_logistic_regression.ipynb) | done | A formula API for a binary outcome. |
| Poisson GLM | [glm_poisson_regression.ipynb](glm_poisson_regression.ipynb) | done | A formula API for a count outcome. |

## How to read this folder

Logistic, then Poisson. A from-scratch logistic model is still planned under [linear models](../../supervised/linear_models/README.md).

## Prerequisites

The root environment, which includes statsmodels.

From the repository root, activate the environment described in the [root README](../../README.md), then start Jupyter in this lab.

```sh
cd labs/statsmodels
jupyter lab
```
