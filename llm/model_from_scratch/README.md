# Model from scratch

Build the model yourself.

Implement the mechanism in NumPy. Attention already lives in the generic transformer block: [attention.py](../../supervised/neural_networks/transformer/attention.py). Running a quantized weight file belongs in `inference_and_serving/`, not here.

Python 3.11.

| Topic | File | Status | Idea |
|---|---|---|---|
| Attention | [attention.py](../../supervised/neural_networks/transformer/attention.py) | done | Scaled dot-product, multi-head, and a causal mask. |
| Byte-pair encoding | — | planned | Learn merge rules and map text to token ids. |
| Rotary positions | [rope.py](rope.py) · [notebook](rope.ipynb) | done | Rotate half-split query and key pairs and check relative scores. |
| KV cache | — | planned | Reuse earlier keys and values during decoding. |
| Minimal GPT | — | planned | Token embeddings, causal self-attention, and next-token training. |
| LoRA | — | planned | Train low-rank adapters on frozen linear layers. |
| int8 math | — | planned | Quantize weights to 8-bit integers and compare the error. |
| Parameter memory | — | planned | Estimate memory from a parameter count and a bytes-per-parameter width. |
