# Statistics, evaluation, and causal inference

Causal estimators are in [causal](causal/README.md). The other folders are still roadmaps for uncertainty, sequential tests, and scoring a language model.

Probability practice that already exists stays in [foundations/probability](../foundations/probability/README.md). This tree starts where a result needs an error bar or a comparison.

```mermaid
flowchart LR
  resample[resampling] --> tests[hypothesis tests]
  tests --> sequential[sequential tests]
  sequential --> causal[causal inference]
  resample --> llm[LLM eval]
  causal --> llm
```

Status: **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Resampling | [resampling](resampling/README.md) | planned | Bootstrap intervals, permutation tests, and cross-validation as resampling. |
| Hypothesis tests | [hypothesis_testing](hypothesis_testing/README.md) | planned | A null, a p-value, and what multiple looks do to the error rate. |
| Sequential tests | [sequential_testing](sequential_testing/README.md) | planned | Optional stopping and an always-valid p-value. |
| Causal methods | [causal](causal/README.md) | done | DiD, synthetic control, IPW, IV, a sharp discontinuity, and cross-fit AIPW. |
| Identification notes | [causal_inference](causal_inference/README.md) | planned | Potential outcomes and the distinction between a contrast and a flexible fit. |
| LLM evaluation | [llm_eval](llm_eval/README.md) | planned | A fixed item set and a paired interval on a metric delta. |

## How to read this folder

1. Resampling.
2. Hypothesis tests.
3. Sequential tests.
4. [Causal methods](causal/README.md), then the identification notes.
5. LLM evaluation, which reuses the bootstrap and a fixed set of items.

## Prerequisites

[Probability](../foundations/probability/README.md) and [classification metrics](../foundations/basics/classification_metrics.ipynb). Python 3.11 is the right environment for new work. The root pin is Python 3.8 and is end of life.
