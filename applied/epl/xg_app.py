from pathlib import Path
from typing import Tuple, Union

import pandas as pd
import streamlit as st
from goal_features import next_match_features, prematch_features
from sklearn.linear_model import PoissonRegressor


# Load and preprocess the dataset
@st.cache
def load_data(file_path: Union[str, Path]) -> pd.DataFrame:
    data = pd.read_csv(file_path, encoding="ISO-8859-1")
    return prematch_features(data)


# Train Poisson regression models
@st.cache
def train_models(data: pd.DataFrame) -> Tuple[PoissonRegressor, PoissonRegressor]:
    history = data.dropna(subset=["HomeTeamGoals", "AwayTeamGoals"])
    features = history[["HomeTeamGoals", "AwayTeamGoals"]]
    model_home = PoissonRegressor().fit(features, history["FTHG"])
    model_away = PoissonRegressor().fit(features, history["FTAG"])
    return model_home, model_away


# Predict goals
def predict_goals(
    home_team: str,
    away_team: str,
    data: pd.DataFrame,
    model_home: PoissonRegressor,
    model_away: PoissonRegressor,
) -> Tuple[float, float]:
    features = next_match_features(data, home_team, away_team)
    pred_home_goals = model_home.predict(features)[0]
    pred_away_goals = model_away.predict(features)[0]
    return pred_home_goals, pred_away_goals


# Main Streamlit app
def main() -> None:
    st.title("EPL Goals Prediction")

    # Load data
    file_path = Path(__file__).resolve().parent / "data" / "epl_results.csv"
    data = load_data(file_path)

    # Train models
    model_home, model_away = train_models(data)

    # Select teams
    home_team = st.selectbox("Select Home Team", data["HomeTeam"].unique())
    away_team = st.selectbox("Select Away Team", data["AwayTeam"].unique())

    # Predict button
    if st.button("Predict"):
        pred_home_goals, pred_away_goals = predict_goals(
            home_team, away_team, data, model_home, model_away
        )
        st.write(f"Predicted goals for {home_team}: {pred_home_goals:.2f}")
        st.write(f"Predicted goals for {away_team}: {pred_away_goals:.2f}")


if __name__ == "__main__":
    main()
