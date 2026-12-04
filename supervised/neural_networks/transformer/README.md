# Transformer

An outline in the notebook template. The attention formula is written. There is no training loop and no module yet.

```mermaid
flowchart LR
  tokens[tokens] --> attn[scaled dot-product attention]
  attn --> ffn[feed-forward]
  ffn --> next[next token]
```

Status: **outline** = notes only; **planned** = not written.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Transformer notebook | [transformer.ipynb](transformer.ipynb) | outline | Sectioned notes for attention, multi-head attention, and the encoder-decoder stack. |
| Transformer module | — | planned | A NumPy forward pass for one attention block. |

## How to read this folder

Read the notebook after the [recurrent nets](../rnn/README.md). Then open the [GPT plan](../gpt/README.md), which is the causal version of this stack.

## Prerequisites

The [MLP](../mlp/README.md) and matrix multiplication. No extra packages for the notes.
