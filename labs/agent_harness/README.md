# Agent harness

Planned exercises for a small assistant loop. This lab needs Python 3.11. The [root environment](../../README.md) is Python 3.8.10 and is end of life.

```mermaid
flowchart LR
  prompt[prompt] --> tool[tool call]
  tool --> result[tool result]
  result --> prompt
  prompt --> stop[step or token limit]
```

| Topic | File | Status | Idea |
|---|---|---|---|
| Tool-result loop | — | planned | Call a tool, append the result, and stop when the model answers. |
| Run limits with JSONL resume | — | planned | Stop at a step or token limit and resume from a JSONL transcript. |
| Chat-history packing | — | planned | Trim earlier turns so the prompt fits a context budget. |
| Evidence cards | — | planned | Answer from retrieved snippets and show each snippet. |

## How to read this folder

The tool loop first, then limits and resume, then packing, then evidence cards.

## Prerequisites

Python 3.11. The [GPT track](../../supervised/neural_networks/gpt/README.md) is the from-scratch model. This lab is the loop around a library model.

## Environment

From the repository root, create a separate Python 3.11 environment for this lab.

```sh
cd labs/agent_harness
python3.11 -m venv .venv
source .venv/bin/activate
```

Install this lab's dependencies in that environment when the exercises are added.
