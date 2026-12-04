# Model from scratch

Build the model yourself.

Implement the mechanism in NumPy. Attention already lives in the generic transformer block: [attention.py](../../supervised/neural_networks/transformer/attention.py). Running a quantized weight file belongs in `inference_and_serving/`, not here.

Python 3.11. As of 2026-12-04 the rows below are plans, except attention.

| Topic | File | Status | Idea |
|---|---|---|---|
| Attention | [attention.py](../../supervised/neural_networks/transformer/attention.py) | done | Scaled dot-product, multi-head, and a causal mask. |
| Byte-pair encoding | — | planned | Learn merge rules and map text to token ids. |
| RoPE and KV cache | — | planned | Rotary positions, and a cache that reuses earlier attention states. |
| Minimal GPT | — | planned | Token embeddings, causal self-attention, and next-token training. |
| LoRA | — | planned | Train low-rank adapters on frozen linear layers. |
| int8 math | — | planned | Quantize weights to 8-bit integers and compare the error. |
| Parameter memory | — | planned | Estimate memory from a parameter count and a bytes-per-parameter width. |
