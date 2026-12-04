# LLM

Three folders, one axis: build the model, run a model, or build with a model.

- [model_from_scratch](model_from_scratch/README.md) means you implement the mechanism.
- [inference_and_serving](inference_and_serving/README.md) means you run a pretrained model. Date the note and name the runtime version.
- [agents_and_tools](agents_and_tools/README.md) means you build with a model: tools, retrieval, loops, and an eval harness. Date the note and name the tool version.

Quantization shows up in two places. Implementing int8 arithmetic is `model_from_scratch/`. Running an already-quantized file, such as GGUF through llama.cpp or Ollama, is `inference_and_serving/`.

```mermaid
flowchart LR
  scratch[model_from_scratch: build the model]
  serve[inference_and_serving: run a pretrained model]
  agents[agents_and_tools: build with a model]
  transformer[supervised transformer block] --> scratch
```

The generic attention block stays in [supervised/neural_networks/transformer](../supervised/neural_networks/transformer/README.md). `model_from_scratch` links to it instead of copying it.

| Folder | Role |
|---|---|
| [model_from_scratch](model_from_scratch/README.md) | Build the model yourself: BPE, RoPE and a KV cache, a minimal GPT, LoRA, and int8 math. |
| [inference_and_serving](inference_and_serving/README.md) | Run a pretrained model: Hugging Face, GGUF, llama.cpp, Ollama, memory, and speed. |
| [agents_and_tools](agents_and_tools/README.md) | Build with a model: tool use, MCP, agent loops, RAG, and an eval harness. |

Python 3.11 for anything new here. The root pin is still Python 3.8.10, which is end of life, and it stays for the older notebooks. Scoring a model is planned in [statistics_and_eval/llm_eval](../statistics_and_eval/llm_eval/README.md).
