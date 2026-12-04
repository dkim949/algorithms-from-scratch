# Agent harness

Planned exercises for a small assistant loop. This lab needs Python 3.11. The [root environment](../../README.md) is Python 3.8.10.

## Environment

From the repository root, create a separate Python 3.11 environment for this lab.

```sh
cd labs/agent_harness
python3.11 -m venv .venv
source .venv/bin/activate
```

Install this lab's dependencies in that environment when the exercises are added.

## Planned exercises

| Exercise | What it implements |
|---|---|
| Tool-result loop | Call a tool, append the tool result, and continue until the model returns a final answer. |
| Run limits with JSONL resume | Stop a run at a step or token limit and resume it from a JSONL transcript. |
| Chat-history packing | Trim earlier turns so the prompt fits a context budget. |
| Mini assistant with evidence cards | Answer from retrieved snippets and show each snippet as an evidence card. |
