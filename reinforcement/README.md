# Reinforcement learning

No implementation is in this folder. The empty modules were removed.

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
| Q-learning | — | planned | A table of action values, updated from one transition at a time. |
| Deep Q-network | — | planned | The same target, with a net instead of a table, after the MLP is familiar. |

## How to read this folder

Q-learning first, on a tiny grid. A deep Q-network only after [the MLP](../supervised/neural_networks/mlp/README.md) trains reliably.

## Prerequisites

Expected value from [probability](../foundations/probability/README.md). A seeded environment so a run can be repeated.
