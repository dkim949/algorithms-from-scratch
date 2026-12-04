# LLM

Three folders. The boundary is what you are allowed to call:

- `internals/` means you implement the mechanism.
- `agent_harness/` and `local_llm/` mean you use a tool or a served model. Date each of those notes and name the tool version. The practice changes quickly.

```mermaid
flowchart LR
  internals[internals: build the mechanism]
  harness[agent_harness: tools and loops]
  local[local_llm: run a model]
  transformer[supervised transformer block] --> internals
```

The generic attention block stays in [supervised/neural_networks/transformer](../supervised/neural_networks/transformer/README.md). Internals links to it instead of copying it.

| Folder | Role |
|---|---|
| [internals](internals/README.md) | From-scratch mechanics: a small GPT, byte-pair encoding, RoPE and a KV cache, LoRA, int8 weights, and a parameter-to-memory count. Attention is the transformer module. |
| [agent_harness](agent_harness/README.md) | Loops, tool calls, and harness limits. Not a model implementation. |
| [local_llm](local_llm/README.md) | Running and serving a local model. Not a training derivation. |

Python 3.11 for anything new here. The root pin is still Python 3.8.10, which is end of life, and it stays for the older notebooks. Scoring a model is planned in [statistics_and_eval/llm_eval](../statistics_and_eval/llm_eval/README.md).
