"""
Unit tests for behavioral feature engineering.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from feature_engineering.behavioral_features import BehavioralFeatureEngine


class TestBehavioralFeatureEngine(unittest.TestCase):
    """Test suite for BehavioralFeatureEngine."""

    def setUp(self):
        self.history = pd.DataFrame(
            {
                "user_id": ["u1"] * 10 + ["u2"] * 10,
                "amount": [100.0, 105.0, 95.0, 110.0, 98.0, 102.0, 104.0, 96.0, 108.0, 99.0]
                + [500.0, 520.0, 480.0, 510.0, 495.0, 505.0, 515.0, 490.0, 502.0, 498.0],
                "timestamp": pd.date_range("2024-01-01 10:00:00", periods=20, freq="12H"),
                "merchant": ["grocery"] * 10 + ["electronics"] * 10,
            }
        )

    def test_initialization_defaults_and_custom(self):
        engine = BehavioralFeatureEngine()
        self.assertEqual(engine.lookback_days, 30)
        self.assertEqual(engine.min_transactions, 5)

        custom = BehavioralFeatureEngine(lookback_days=60, min_transactions=10)
        self.assertEqual(custom.lookback_days, 60)
        self.assertEqual(custom.min_transactions, 10)

    def test_fit_builds_user_profiles(self):
        engine = BehavioralFeatureEngine(min_transactions=5)
        engine.fit(self.history, merchant_col="merchant")

        u1_profile = engine.get_user_profile("u1")
        self.assertAlmostEqual(u1_profile["amount_mean"], 101.7, places=1)
        self.assertIn("grocery", u1_profile["top_merchants"])
        self.assertEqual(u1_profile["total_txns"], 10)

    def test_unseen_user_uses_default_profile(self):
        engine = BehavioralFeatureEngine(min_transactions=5)
        engine.fit(self.history)
        unknown = engine.get_user_profile("unknown_user")
        self.assertEqual(unknown["total_txns"], 0)
        self.assertEqual(unknown["amount_mean"], 100)

    def test_outlier_detection_on_anomalous_transaction(self):
        engine = BehavioralFeatureEngine(min_transactions=5)
        engine.fit(self.history, merchant_col="merchant")

        test_df = pd.DataFrame(
            {
                "user_id": ["u1", "u1"],
                "amount": [100.0, 1500.0],
                "timestamp": pd.to_datetime(["2024-02-01 12:00:00", "2024-02-01 02:00:00"]),
                "merchant": ["grocery", "luxury_watch"],
            }
        )
        result = engine.transform(test_df)

        self.assertEqual(result.loc[0, "is_amount_outlier"], 0)
        self.assertEqual(result.loc[1, "is_amount_outlier"], 1)
        self.assertEqual(result.loc[1, "exceeds_historical_max"], 1)
        self.assertEqual(result.loc[1, "is_new_merchant"], 1)
        self.assertGreater(result.loc[1, "behavioral_risk_score"], result.loc[0, "behavioral_risk_score"])
        self.assertTrue((result["behavioral_risk_score"] >= 0).all())
        self.assertTrue((result["behavioral_risk_score"] <= 100).all())

    def test_kaggle_columns_without_fit(self):
        df = pd.DataFrame({"Time": [0, 3600, 7200], "Amount": [25.0, 40.0, 1200.0]})
        engine = BehavioralFeatureEngine()
        result = engine.transform(df)
        self.assertIn("behavioral_risk_score", result.columns)
        self.assertIn("amount_z_score", result.columns)
        self.assertNotIn("user_id", result.columns)

    def test_empty_dataframe(self):
        empty = pd.DataFrame(columns=["user_id", "amount", "timestamp"])
        engine = BehavioralFeatureEngine()
        result = engine.fit_transform(empty)
        self.assertTrue(result.empty)


if __name__ == "__main__":
    unittest.main()
