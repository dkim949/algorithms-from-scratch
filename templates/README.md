# Templates

Skeletons for a new exercise. They are not part of the learning path.

```mermaid
flowchart LR
  notes[notebook template] --> module[module template]
  module --> tests[pytest]
```

## Contents

| Topic | File | Status | Idea |
|---|---|---|---|
| Module shape | [module_template.py](module_template.py) | done | A mean baseline that shows the docstring, `fit` / `predict`, a seed, and a demo. |
| Notebook shape | [notebook_template.ipynb](notebook_template.ipynb) | done | The eight sections every notebook should follow. |

## How to read this folder

1. Read [CONTRIBUTING.md](../CONTRIBUTING.md).
2. Copy the module template when the exercise is a `.py` file.
3. Copy the notebook template when the exercise is a walkthrough.

## Prerequisites

NumPy. The module demo compares against scikit-learn only when that library is already installed.
