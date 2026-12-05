"""Goal-history features available before kickoff and after the last result."""

import pandas as pd


def prematch_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Build rolling means from each team's previous ten games at the same venue."""
    matches = matches.copy()
    matches["DateTime"] = pd.to_datetime(matches["DateTime"], utc=True)
    matches = matches.sort_values("DateTime", kind="stable")
    for team, goals, feature in [("HomeTeam", "FTHG", "HomeTeamGoals"),
                                 ("AwayTeam", "FTAG", "AwayTeamGoals")]:
        matches[feature] = matches.groupby(team)[goals].transform(
            lambda history: history.shift(1).rolling(10, min_periods=1).mean()
        )
    return matches


def next_match_features(matches: pd.DataFrame, home_team: str, away_team: str) -> pd.DataFrame:
    """Use all completed results for a hypothetical match after the dataset ends."""
    home = matches.loc[matches["HomeTeam"] == home_team, "FTHG"].tail(10)
    away = matches.loc[matches["AwayTeam"] == away_team, "FTAG"].tail(10)
    return pd.DataFrame({"HomeTeamGoals": [home.mean()], "AwayTeamGoals": [away.mean()]})
