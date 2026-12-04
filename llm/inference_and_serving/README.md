# Inference and serving

Run a pretrained model.

Download or load an open model and measure it. Date every note and name the runtime version. As of 2026-12-04 no runtime is pinned and no exercise is written. Do not commit weights. Implementing int8 arithmetic belongs in `model_from_scratch/`.

| Topic | File | Status | Idea |
|---|---|---|---|
| Load an open model | — | planned | Download a pretrained model with Hugging Face and record the library version. |
| Run a quantized file | — | planned | Serve a GGUF (or similar) file with llama.cpp or Ollama and record that tool's version. |
| Memory and speed | — | planned | Measure resident memory and tokens per second on the machine you used. |
| Load an adapter | — | planned | Attach a LoRA file the server already accepts. Training the adapter is in `model_from_scratch/`. |
