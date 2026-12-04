# Internals

Implement the mechanism. Nothing in this folder is a served model. Attention already lives in the generic transformer block: [attention.py](../../supervised/neural_networks/transformer/attention.py).

Python 3.11. As of 2026-12-04 the rows below are plans, except attention.

| Topic | File | Status | Idea |
|---|---|---|---|
| Attention | [attention.py](../../supervised/neural_networks/transformer/attention.py) | done | Scaled dot-product, multi-head, and a causal mask. |
| Minimal GPT | — | planned | Token embeddings, causal self-attention, and next-token training. |
| Byte-pair encoding | — | planned | Learn merge rules and map text to token ids. |
| RoPE and KV cache | — | planned | Rotary positions, and a cache that reuses earlier attention states. |
| Token by token | — | planned | Sample one token and append it to the context. |
| LoRA | — | planned | Train low-rank adapters on frozen linear layers. |
| int8 quantization | — | planned | Quantize weights to 8-bit integers and compare the error. |
| Parameter memory | — | planned | Estimate memory from a parameter count and a bytes-per-parameter width. |
