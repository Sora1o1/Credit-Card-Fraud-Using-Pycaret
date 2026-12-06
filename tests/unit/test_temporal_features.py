"""
Unit tests for temporal feature engineering.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from feature_engineering.temporal_features import TemporalFeatureEngine


class TestTemporalFeatureEngine(unittest.TestCase):
    """Test suite for TemporalFeatureEngine."""

    def test_temporal_flags_and_cyclical_encoding(self):
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    [
                        "2024-01-15 14:30:00",  # Weekday afternoon
                        "2024-01-15 03:00:00",  # Peak fraud hour + night
                        "2024-01-20 23:30:00",  # Weekend night
                    ]
                ),
                "account_creation": pd.to_datetime(
                    [
                        "2022-01-01",
                        "2024-01-12",  # 3 days old
                        "2023-06-01",
                    ]
                ),
            }
        )

        engine = TemporalFeatureEngine()
        result = engine.transform(df, account_creation_col="account_creation")

        self.assertEqual(result.loc[0, "is_business_hours"], 1)
        self.assertEqual(result.loc[0, "is_night"], 0)
        self.assertEqual(result.loc[1, "is_peak_fraud_hour"], 1)
        self.assertEqual(result.loc[1, "is_very_new_account"], 1)
        self.assertEqual(result.loc[2, "is_weekend"], 1)
        self.assertEqual(result.loc[2, "is_night"], 1)

        # Cyclical features bounded in [-1, 1]
        for col in ["hour_sin", "hour_cos", "day_sin", "day_cos", "month_sin", "month_cos"]:
            self.assertTrue((result[col] >= -1.0).all())
            self.assertTrue((result[col] <= 1.0).all())

    def test_kaggle_numeric_time_fallback(self):
        df = pd.DataFrame({"Time": [0.0, 10800.0, 50400.0], "Amount": [10.0, 20.0, 30.0]})
        engine = TemporalFeatureEngine()
        result = engine.transform(df)
        self.assertEqual(result["hour"].tolist(), [0, 3, 14])
        self.assertEqual(result["is_peak_fraud_hour"].tolist(), [0, 1, 0])

    def test_missing_time_column_raises_key_error(self):
        df = pd.DataFrame({"Amount": [10.0]})
        engine = TemporalFeatureEngine()
        with self.assertRaises(KeyError):
            engine.transform(df)

    def test_repeated_transform_no_duplicate_feature_names(self):
        df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=3, freq="1H")})
        engine = TemporalFeatureEngine()
        engine.transform(df)
        names = list(engine.get_feature_names())
        engine.transform(df)
        self.assertEqual(engine.get_feature_names(), names)


if __name__ == "__main__":
    unittest.main()
