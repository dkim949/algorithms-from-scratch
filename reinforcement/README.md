# Reinforcement learning

Tabular Q-learning is implemented. A deep Q-network stays planned: it needs a stable function approximator and is not a small extra on the table.

```mermaid
flowchart LR
  state[state] --> action[action]
  action --> reward[reward]
  reward --> q[update a value]
  q --> state
```

Status: **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Q-learning | [q_learning.py](q_learning.py) | done | A table of action values on an empty grid. |
| Deep Q-network | — | planned | The same target, with a net instead of a table. Left off until the MLP is the easy part. |

## How to read this folder

Q-learning first, on a tiny grid. A deep Q-network only after [the MLP](../supervised/neural_networks/mlp/README.md) trains reliably.

## Prerequisites

Expected value from [probability](../foundations/probability/README.md). A seeded environment so a run can be repeated.
