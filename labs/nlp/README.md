# NLP lab

Classify 20 Newsgroups posts by topic with scikit-learn. The Python pipeline builds TF-IDF features, fits a multinomial Naive Bayes model and displays its evaluation. The notebook also explores bag-of-words features.

```mermaid
flowchart LR
  posts[20 Newsgroups] --> tfidf[TF-IDF]
  tfidf --> nb[multinomial Naive Bayes]
  nb --> scores[evaluation]
```

| Topic | File | Status | Idea |
|---|---|---|---|
| Pipeline | [naive_bayes_news_clf/run.py](naive_bayes_news_clf/run.py) | done | TF-IDF, Naive Bayes, and a printed evaluation. |
| Notebook | [naive_bayes_news_clf/notebooks/naive_bayes_news_clf.ipynb](naive_bayes_news_clf/notebooks/naive_bayes_news_clf.ipynb) | done | The same model, plus a bag-of-words look. |

## How to read this folder

Run `run.py`, then open the notebook if you want the plots.

## Prerequisites

The Python 3.11 environment below. This is a library lab, not a from-scratch classifier. The [MIT license](LICENSE) applies to this NLP lab.

## Environment

From the repository root, create a separate Python 3.11 environment for the lab.

```sh
cd labs/nlp
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r naive_bayes_news_clf/requirements.txt
```

## Data

The script and notebook use scikit-learn's 20 Newsgroups train and test splits. The first run downloads the corpus into scikit-learn's local data cache. Later runs reuse the cache.

## Run

From `labs/nlp/` with the environment active, run the [classification pipeline](naive_bayes_news_clf/run.py).

```sh
python naive_bayes_news_clf/run.py
```

To explore the [notebook](naive_bayes_news_clf/notebooks/naive_bayes_news_clf.ipynb) interactively, install its additional tools in the same environment.

```sh
python -m pip install pandas jupyterlab
jupyter lab naive_bayes_news_clf/notebooks
```

This lab comes from [natural_language_processing](https://github.com/dkim949/natural_language_processing). The [original Conda environment](environment.yml) is available for reference. The [MIT license](LICENSE) applies to this NLP lab.
