# Premier League

Match results from August 1993 to April 2022. From `applied/epl/`: `streamlit run analysis_app.py`, `streamlit run xg_app.py`, or the modeling notebook. For the Python 3.11 test environment, add `scikit-learn==1.5.2`, `matplotlib`, `xgboost`, `streamlit==1.24.1`, and `pyarrow==16.1.0`. The PyArrow pin keeps Streamlit compatible with the repository’s NumPy 1.26.4. The optional XGBoost notebook cells on macOS also need an OpenMP runtime (`libomp.dylib`) visible to the dynamic loader.

| Topic | File | Status | Idea |
|---|---|---|---|
| Season explorer | [analysis_app.py](analysis_app.py) | done | Results by team and season. |
| Goal app | [xg_app.py](xg_app.py) | done | Goals for a pair of teams. |
| Modeling notebook | [goal_prediction.ipynb](goal_prediction.ipynb) | done | Poisson regression and an XGBoost comparison. |
| Results table | [data/epl_results.csv](data/epl_results.csv) | done | The bundled match table. |

The notebook trains on earlier kickoffs and evaluates on later matches. Each prediction uses only completed matches, including earlier results in the holdout. The app fits all eligible historical matches to forecast a subsequent fixture.
