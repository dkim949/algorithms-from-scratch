"""Regression checks for the two synthetic R4 experiments."""

import unittest

import numpy as np

from round4 import forecasts, point_f1, sales_mae, telemetry_fixture, telemetry_scores


class RoundFourTests(unittest.TestCase):
    def test_week_repeat_cycles_while_week_mean_stays_flat(self) -> None:
        result = forecasts(np.arange(10), horizon=9)
        np.testing.assert_array_equal(result["week_repeat"], [3, 4, 5, 6, 7, 8, 9, 3, 4])
        np.testing.assert_array_equal(result["week_mean"], np.full(9, 6))
        self.assertNotIn("excluded_future_mean", result)

    def test_sales_replay(self) -> None:
        scores = sales_mae()
        self.assertEqual({name: round(x, 4) for name, x in scores.items()}, {
            "last": 7.2421,
            "week_mean": 4.0867,
            "week_repeat": 3.4592,
            "trend_weekday": 1.7195,
            "excluded_future_mean": 3.4297,
        })

    def test_telemetry_replay(self) -> None:
        _, labels = telemetry_fixture()
        np.testing.assert_array_equal(
            np.flatnonzero(labels[350:]) + 350, np.r_[352:360, 450:458]
        )
        scores = telemetry_scores()
        self.assertEqual(scores["positive_points"], 16)
        self.assertEqual(scores["episodes"], 2)
        self.assertAlmostEqual(scores["threshold"], 4.6771, places=4)
        self.assertAlmostEqual(scores["point_f1"], 0.6087, places=4)
        self.assertAlmostEqual(scores["random_f1"], 0.1895, places=4)
        self.assertAlmostEqual(scores["excluded_full_series_f1"], 0.6087, places=4)

    def test_f1_with_no_positives(self) -> None:
        empty = np.zeros(3, dtype=bool)
        self.assertEqual(point_f1(empty, empty), 0.0)


if __name__ == "__main__":
    unittest.main()
