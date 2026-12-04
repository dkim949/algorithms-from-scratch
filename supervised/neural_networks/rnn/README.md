# Recurrent networks

Sequence models. The RNN and LSTM notebooks contain implementations. The GRU and sequence-to-sequence files are outlines: the formulas are written, and the code cells are empty.

```mermaid
flowchart LR
  x0[x_t] --> rnn[hidden state]
  rnn --> x1[next step]
  rnn --> lstm[LSTM]
  lstm --> gru[GRU]
  gru --> s2s[sequence to sequence]
```

Status: **done** = file is in the tree; **outline** = notes only.

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| RNN | [rnn.ipynb](rnn.ipynb) | done | Carry a hidden state across steps. |
| LSTM | [lstm.ipynb](lstm.ipynb) | done | Add a cell state and three gates. |
| GRU | [gru.ipynb](gru.ipynb) | outline | Two gates instead of the LSTM's three. Notes only. |
| Sequence to sequence | [seq2seq.ipynb](seq2seq.ipynb) | outline | An encoder state as the decoder's start. Notes only. |

## How to read this folder

1. RNN.
2. LSTM.
3. GRU outline, as a comparison, not as a working model.
4. Sequence-to-sequence outline, then the [transformer outline](../transformer/README.md).

## Prerequisites

The [MLP](../mlp/README.md). The LSTM notebook's saved outputs that contained a local path were removed.
