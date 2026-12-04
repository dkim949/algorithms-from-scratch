# Premier League match analysis and goal prediction

Explore team performance across seasons and use scikit-learn Poisson regression to estimate home and away goals. The [modeling notebook](goal_prediction.ipynb) also compares XGBoost.

```mermaid
flowchart LR
  results[match results] --> explore[season tables]
  results --> poisson[Poisson goals]
  poisson --> xgb[XGBoost comparison]
```

| Topic | File | Status | Idea |
|---|---|---|---|
| Season explorer | [analysis_app.py](analysis_app.py) | done | Streamlit view of results by team and season. |
| Goal app | [xg_app.py](xg_app.py) | done | Predict goals for a pair of teams. |
| Modeling notebook | [goal_prediction.ipynb](goal_prediction.ipynb) | done | Poisson regression and an XGBoost comparison. |
| Results table | [data/epl_results.csv](data/epl_results.csv) | done | Match results from August 1993 to April 2022. |

## How to read this folder

The notebook if you want the model. Either app if you want the same table in a browser.

## Prerequisites

The root environment, plus Streamlit and XGBoost as below. This is an application of library models, not a from-scratch Poisson regression.

## Data and environment

The project includes [match results](data/epl_results.csv) from August 1993 to April 2022. The apps locate this CSV beside their scripts.

With the [root Python 3.8 environment](../../README.md) active, install Streamlit for the apps. The notebook also imports XGBoost for its final model.

```sh
cd applied/epl
python -m pip install "streamlit==1.24.1" xgboost
```

## Run

From `applied/epl/`, choose one entry point.

| Exercise | Command |
|---|---|
| Explore results by team and season | `python -m streamlit run analysis_app.py` |
| Predict goals for a pair of teams | `python -m streamlit run xg_app.py` |
| Compare the models interactively | `jupyter lab goal_prediction.ipynb` |
