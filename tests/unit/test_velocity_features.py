"""
Unit tests for velocity feature engineering.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from feature_engineering.velocity_features import VelocityFeatureEngine


class TestVelocityFeatureEngine(unittest.TestCase):
    """Test suite for VelocityFeatureEngine."""

    def setUp(self):
        self.sample_df = pd.DataFrame(
            {
                "user_id": ["u1", "u1", "u1", "u1", "u2", "u2"],
                "timestamp": pd.to_datetime(
                    [
                        "2024-01-01 10:00:00",
                        "2024-01-01 10:02:00",
                        "2024-01-01 10:04:00",
                        "2024-01-01 14:00:00",
                        "2024-01-01 09:00:00",
                        "2024-01-02 09:00:00",
                    ]
                ),
                "amount": [50.0, 75.0, 80.0, 120.0, 30.0, 40.0],
            }
        )

    def test_initialization_defaults_and_custom(self):
        engine = VelocityFeatureEngine()
        self.assertEqual(engine.windows, ["1H", "6H", "24H", "7D"])
        self.assertEqual(engine.rapid_fire_threshold, 300)

        custom = VelocityFeatureEngine(windows=["1H", "24H"], rapid_fire_threshold=120)
        self.assertEqual(custom.windows, ["1H", "24H"])
        self.assertEqual(custom.rapid_fire_threshold, 120)

    def test_fit_transform_generates_expected_columns(self):
        engine = VelocityFeatureEngine(windows=["1H", "24H"])
        result = engine.fit_transform(self.sample_df)

        expected_cols = [
            "count_1H",
            "velocity_1H",
            "is_velocity_spike_1H",
            "count_24H",
            "velocity_24H",
            "is_velocity_spike_24H",
            "velocity_ratio",
            "is_accelerating",
            "count_delta",
            "time_since_last_txn",
            "is_rapid_fire",
            "seconds_per_txn",
        ]
        for col in expected_cols:
            self.assertIn(col, result.columns)

        self.assertEqual(len(result), len(self.sample_df))
        self.assertEqual(len(engine.get_feature_names()), len(set(engine.get_feature_names())))

    def test_rapid_fire_detection(self):
        engine = VelocityFeatureEngine(windows=["1H", "24H"], rapid_fire_threshold=300)
        result = engine.fit_transform(self.sample_df)

        u1_rows = result[result["user_id"] == "u1"].reset_index(drop=True)
        # Second and third u1 transactions are 120s apart (< 300s)
        self.assertEqual(u1_rows.loc[1, "is_rapid_fire"], 1)
        self.assertEqual(u1_rows.loc[2, "is_rapid_fire"], 1)
        # Fourth u1 transaction is 3h56m later (> 300s)
        self.assertEqual(u1_rows.loc[3, "is_rapid_fire"], 0)

    def test_rolling_window_counts_prior_transactions(self):
        engine = VelocityFeatureEngine(windows=["1H", "24H"])
        result = engine.fit_transform(self.sample_df)

        u1_rows = result[result["user_id"] == "u1"].reset_index(drop=True)
        self.assertEqual(u1_rows.loc[0, "count_1H"], 0)
        self.assertEqual(u1_rows.loc[1, "count_1H"], 1)
        self.assertEqual(u1_rows.loc[2, "count_1H"], 2)
        self.assertEqual(u1_rows.loc[3, "count_1H"], 0)
        self.assertEqual(u1_rows.loc[3, "count_24H"], 3)

    def test_kaggle_numeric_time_fallback_without_fit(self):
        df = pd.DataFrame({"Time": [0, 60, 120, 5000], "Amount": [10.0, 20.0, 30.0, 40.0]})
        engine = VelocityFeatureEngine(windows=["1H", "24H"])
        result = engine.transform(df)
        self.assertIn("count_1H", result.columns)
        self.assertNotIn("user_id", result.columns)
        self.assertEqual(result["is_rapid_fire"].iloc[1], 1)

    def test_empty_dataframe(self):
        empty = pd.DataFrame(columns=["user_id", "timestamp", "amount"])
        engine = VelocityFeatureEngine()
        result = engine.fit_transform(empty)
        self.assertTrue(result.empty)

    def test_repeated_transform_does_not_duplicate_feature_names(self):
        engine = VelocityFeatureEngine(windows=["1H", "24H"])
        engine.fit(self.sample_df)
        engine.transform(self.sample_df)
        first_names = list(engine.get_feature_names())
        engine.transform(self.sample_df)
        self.assertEqual(engine.get_feature_names(), first_names)


if __name__ == "__main__":
    unittest.main()
