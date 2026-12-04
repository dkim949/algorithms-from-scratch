# LLM from scratch

Planned notebooks for a small GPT, in reading order. Nothing in this folder is implemented yet. This track needs Python 3.11. The [root environment](../../../README.md) is Python 3.8.10, which is end of life and stays pinned for the older notebooks.

```mermaid
flowchart LR
  micro[minimal GPT] --> bpe[byte-pair encoding]
  bpe --> rope[RoPE and KV cache]
  rope --> gen[token by token]
  gen --> lora[LoRA]
```

Status: **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Minimal GPT | `01_microgpt` | planned | Token embeddings, causal self-attention, and next-token training. |
| Byte-pair encoding | `02_bpe_tokenizer` | planned | Learn merge rules and map text to token ids. |
| RoPE and KV cache | `03_rope_kv_cache` | planned | Rotary positions, and a cache that reuses earlier attention states. |
| Token by token | `04_token_by_token` | planned | Sample one token and append it to the context. |
| LoRA | `05_lora` | planned | Train low-rank adapters on frozen linear layers. |

## How to read this folder

Read the rows from top to bottom when the notebooks exist. Before that, read the [transformer outline](../transformer/README.md) and the [MLP](../mlp/README.md).

## Prerequisites

Python 3.11, separate from the root 3.8 environment. Matrix multiplication and the attention formula in the transformer outline.

## Environment

From the repository root, create a separate Python 3.11 environment for this track.

```sh
cd supervised/neural_networks/gpt
python3.11 -m venv .venv
source .venv/bin/activate
```

Install this track's dependencies in that environment when the notebooks are added.

The library-side companions are [local LLM](../../../labs/local_llm/README.md) and [agent harness](../../../labs/agent_harness/README.md). How to score a model is planned in [LLM eval](../../../statistics_and_eval/llm_eval/README.md).
