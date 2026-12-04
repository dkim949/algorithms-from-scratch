# Local LLM

Planned exercises for a model running on a Mac. This lab needs Python 3.11. The [root environment](../../README.md) is Python 3.8.10 and is end of life.

```mermaid
flowchart LR
  weights[local weights] --> run[generate]
  run --> few[few-shot scores]
  few --> items[fixed item ids]
```

| Topic | File | Status | Idea |
|---|---|---|---|
| Local model on a Mac | — | planned | Connect to a local model and measure memory and speed. |
| Few-shot effect | — | planned | Score few-shot examples on a fixed set of item ids, including ids that got worse. |
| LoRA adapter | — | planned | Load a low-rank adapter on the local model. |
| Parameter-to-memory calculator | — | planned | Estimate memory from a parameter count and a bytes-per-parameter width. |
| int8 quantization | — | planned | Quantize weights to 8-bit integers and compare memory. |

## How to read this folder

The local model first, then the few-shot score, then adapters and quantization. Scoring rules that should outlive one vendor live in [LLM eval](../../statistics_and_eval/llm_eval/README.md).

## Prerequisites

Python 3.11 and a machine that can hold the model. Do not commit weights.

## Environment

From the repository root, create a separate Python 3.11 environment for this lab.

```sh
cd labs/local_llm
python3.11 -m venv .venv
source .venv/bin/activate
```

Install this lab's dependencies in that environment when the exercises are added.
