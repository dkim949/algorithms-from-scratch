# Local LLM

Planned exercises for a model running on a Mac. This lab needs Python 3.11. The [root environment](../../README.md) is Python 3.8.10.

## Environment

From the repository root, create a separate Python 3.11 environment for this lab.

```sh
cd labs/local_llm
python3.11 -m venv .venv
source .venv/bin/activate
```

Install this lab's dependencies in that environment when the exercises are added.

## Planned exercises

| Exercise | What it implements |
|---|---|
| Local model on a Mac | Connect to a local model and measure memory use and generation speed. |
| Few-shot effect | Score few-shot examples against a fixed set of item IDs and against item IDs that have regressed. |
| LoRA adapter | Load a low-rank adapter on the local model. |
| Parameter-to-memory calculator | Estimate memory from a parameter count and a bytes-per-parameter width. |
| int8 quantization | Quantize weights to 8-bit integers and compare memory with the unquantized model. |
