# Contributing

New exercises should show the mechanism in code a reader can finish in one sitting. From-scratch NumPy stays separate from library labs and from dataset applications.

The layout is shallow: `category/topic/file`, about three levels.

## Where a file goes

| Path | Put it here when |
|---|---|
| `foundations/` | The exercise is a tool used by later models: metrics, probability, array practice, optimization. |
| `supervised/` | The exercise predicts a label or a number from scratch. |
| `supervised/neural_networks/` | The exercise is one network family: `mlp`, `cnn`, `rnn`, or `transformer`. |
| `unsupervised/` | The exercise has no prediction target. Topic-model notebooks stay beside `unsupervised/bbc/` because they tell the reader to run in that folder. |
| `reinforcement/` | The exercise is control with reward. |
| `statistics_and_eval/` | The exercise is uncertainty, a test, or an evaluation of a model. A causal contrast or an identification note goes in `statistics_and_eval/causal/`. |
| `llm/model_from_scratch/` | You implement an LLM mechanism: BPE, RoPE, a small GPT, LoRA, int8 arithmetic. Attention stays in `supervised/neural_networks/transformer/`. |
| `llm/inference_and_serving/` | You run a pretrained model, including an already-quantized file. Date the note and name the runtime version. |
| `llm/agents_and_tools/` | You build with a model: tools, MCP, loops, RAG, an eval harness. Date the note and name the tool version. |
| `labs/` | The exercise teaches a library that is not an LLM harness. PyTorch and the NLP lab keep their own environments. |
| `applied/` | The point is a dataset or an API, not a new algorithm. |
| `utils/` | The code is shared loading or preprocessing, not a second copy of a model. |
| `templates/` | The file is a skeleton, not an exercise. |
| `tests/` | The file checks a from-scratch module with pytest. |

Do not add `supervised/nlp/`. A scikit-learn text classifier belongs in `labs/nlp/`. A from-scratch language model belongs in `llm/model_from_scratch/`. Do not add another folder level under the ones already here.

There is no `foundations/linear_algebra/` folder yet. Add it when the first note exists. Until then, list the idea in the foundations README.

Empty files do not belong in git. Put the planned idea in that folder's README.

## Module shape

Copy [templates/module_template.py](templates/module_template.py).

1. The module docstring states the idea and writes the math.
2. Numbered comments mark the sections.
3. The implementation is NumPy. Scaling, impurity, and metrics that the algorithm needs live in the file.
4. Estimators expose `fit` and `predict`. A procedure can be a function instead.
5. If anything is random, the constructor takes `seed` and uses `numpy.random.default_rng`.
6. `if __name__ == "__main__":` runs a tiny demo.
7. A reference library is imported only inside that demo, and only to check a number. Importing the module must work without that library.

Run a module demo from the repository root with `python path/to/module.py` only when the file has no package import. The linear-regression modules are imported by filename from `supervised/linear_models/`, which is how their notebook loads them.

## Notebook shape

Copy [templates/notebook_template.ipynb](templates/notebook_template.ipynb). Sections, in this order:

1. Predict. Two to four questions, asked before any code runs. Hide the answers in a `<details>` block at the end.
2. Worked example. A minimal implementation. Label subgoals as comments (`# Step 1: ...`). Put each equation in a comment on the line that implements it.
3. Faded example. The same pattern with the key lines replaced by `# TODO`.
4. Generate. Empty stubs with signatures and docstrings. The learner fills these in. pytest on the module is the check.
5. Self-explain. Three to five prompts that start with "Explain why".
6. Retrieval cards. Five to ten lines of `Q: ...` / `A: ...`.

The first line of the notebook is `Prerequisites / expertise: ...`. If the topic is familiar, say to skip Worked example and Faded example and go to Generate. If it is new, name it and say to do worked, then faded, then generate. RoPE, LoRA, and attention are new.

Do not compare a library inside the notebook. pytest does that, against NumPy, scikit-learn, SciPy, PyTorch, or tiktoken when that library is the reference.

At most one concept diagram, with tensor shapes written on it, and one plot. No decorative images. An interactive widget is for two or three topics, such as attention, and is not the default.

Attempt Generate yourself before asking a model to write it. An AI-written explanation is an answer key.

The notebooks that already follow this sequence are the ones next to the new modules, including [attention](supervised/neural_networks/transformer/transformer.ipynb). Older notebooks are not all converted yet.

## Notebook outputs

Clear outputs before committing so a local username or temp path cannot be stored in git.

```sh
python -m pip install nbstripout
nbstripout path/to/notebook.ipynb
```

[pyproject.toml](pyproject.toml) sets `[tool.nbstripout]`. Installing the git filter is optional:

```sh
nbstripout --install
```

The repository does not require the filter. A commit still works when `nbstripout` is not installed.

## Tests and Python versions

Python 3.8 is end of life. [requirements.txt](requirements.txt) stays pinned for the original notebooks. Tests use Python 3.11 and [requirements-dev.txt](requirements-dev.txt). GitHub Actions runs pytest on 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Public text

Write repository text in English. The root [LICENSE](LICENSE) is MIT, copyright dkim949. [labs/nlp/LICENSE](labs/nlp/LICENSE) stays with that lab. Do not add employer names, private notes, or a path from your machine.
