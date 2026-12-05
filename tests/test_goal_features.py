import numpy as np
import pandas as pd

from applied.epl.goal_features import next_match_features, prematch_features


def test_prematch_and_next_fixture_use_only_available_results():
    data = pd.DataFrame({"DateTime": ["2020-01-03", "2020-01-01", "2020-01-02"],
                         "HomeTeam": ["A"] * 3, "AwayTeam": ["B"] * 3,
                         "FTHG": [9, 1, 3], "FTAG": [0, 4, 2]})
    matches = prematch_features(data)
    np.testing.assert_allclose(matches["HomeTeamGoals"], [np.nan, 1, 2])
    np.testing.assert_allclose(matches["AwayTeamGoals"], [np.nan, 4, 3])
    np.testing.assert_allclose(next_match_features(matches, "A", "B"), [[13/3, 2]])
