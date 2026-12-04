# LLM evaluation

Score a model on a fixed set of items, and put an interval on the difference versus another model. No files yet. Running a local model is the [local LLM lab](../../labs/local_llm/README.md). This folder is the measurement.

```mermaid
flowchart LR
  items[fixed items] --> scores[per-item scores]
  scores --> paired[paired bootstrap]
  paired --> delta[a metric delta]
  ids[item ids] --> regress[which ids moved]
```

Status: **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Fixed item set | — | planned | Freeze the prompts and the grader before looking at the model. |
| Paired bootstrap | — | planned | Resample items, not tokens, to interval a difference of means. |
| Item regression | — | planned | List the item ids that improved and the ids that got worse. |
| Contamination | — | planned | A check for items the model may have memorized, kept separate from the score. |

## How to read this folder

The fixed set first. A metric without a frozen set moves when the set moves. Then the paired bootstrap from [resampling](../resampling/README.md). Then the item-id breakdown. Contamination last, as a threat to the score rather than as another leaderboard column.

## Prerequisites

[Resampling](../resampling/README.md). The [GPT track](../../supervised/neural_networks/gpt/README.md) and the [local LLM lab](../../labs/local_llm/README.md) produce the systems this folder would score. Neither is required to write the bootstrap.
