# Premier League match analysis and goal prediction

Explore team performance across seasons and use scikit-learn Poisson regression to estimate home and away goals. The [modeling notebook](goal_prediction.ipynb) also compares XGBoost.

## Data and environment

The project includes [match results](data/epl_results.csv) from August 1993 to April 2022. The apps locate this CSV beside their scripts.

With the [root Python 3.8 environment](../../README.md) active, install Streamlit for the apps. The notebook also imports XGBoost for its final model.

```sh
cd projects/epl
python -m pip install "streamlit==1.24.1" xgboost
```

## Run

From `projects/epl/`, choose one entry point.

| Exercise | Command |
|---|---|
| Explore results by team and season | `python -m streamlit run analysis_app.py` |
| Predict goals for a pair of teams | `python -m streamlit run xg_app.py` |
| Compare the models interactively | `jupyter lab goal_prediction.ipynb` |
