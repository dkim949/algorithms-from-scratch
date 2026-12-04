# LLM from scratch

Planned notebooks for a small GPT, in reading order. This track needs Python 3.11. The [root environment](../../../README.md) is Python 3.8.10.

## Environment

From the repository root, create a separate Python 3.11 environment for this track.

```sh
cd supervised/neural_networks/gpt
python3.11 -m venv .venv
source .venv/bin/activate
```

Install this track's dependencies in that environment when the notebooks are added.

## Planned notebooks

| Notebook | What it implements |
|---|---|
| `01_microgpt` | A minimal GPT: token embeddings, causal self-attention, and next-token training. |
| `02_bpe_tokenizer` | Byte-pair encoding that learns merge rules and maps text to token ids. |
| `03_rope_kv_cache` | Rotary position embeddings and a key/value cache that reuses earlier attention states. |
| `04_token_by_token` | Autoregressive generation that samples one token at a time and appends it to the context. |
| `05_lora` | Low-rank adapters trained on frozen linear layers. |
