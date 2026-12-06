"""
Integration tests for the end-to-end fraud detection pipeline.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from api.predictor import FraudPredictor
from src.feature_engineering import (
    BehavioralFeatureEngine,
    RiskScorer,
    TemporalFeatureEngine,
    VelocityFeatureEngine,
)
from src.training import generate_synthetic_fraud_data, train_and_save


class TestEndToEndPipeline(unittest.TestCase):
    """End-to-end feature engineering, training, and prediction integration tests."""

    def setUp(self):
        self.df = generate_synthetic_fraud_data(n_samples=250, fraud_ratio=0.04, random_state=42)
        self.df["user_id"] = [f"user_{i % 10}" for i in range(len(self.df))]
        self.df["timestamp"] = pd.to_datetime(self.df["Time"], unit="s", origin="2013-09-01")

    def test_full_feature_engineering_and_risk_scoring_pipeline(self):
        df = self.df.copy()
        df = VelocityFeatureEngine(windows=["1H", "24H"]).fit_transform(df)
        df = BehavioralFeatureEngine(min_transactions=3).fit_transform(df, amount_col="Amount")
        df = TemporalFeatureEngine().transform(df)
        df = RiskScorer().calculate_risk_score(df)

        for col in [
            "count_1H",
            "behavioral_risk_score",
            "is_night",
            "composite_risk_score",
            "risk_decision",
        ]:
            self.assertIn(col, df.columns)

        self.assertTrue((df["composite_risk_score"] >= 0).all())
        self.assertTrue((df["composite_risk_score"] <= 100).all())
        self.assertTrue(df["risk_decision"].isin({"APPROVE", "REVIEW", "DECLINE"}).all())

    def test_train_model_and_serve_via_predictor(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "e2e_model.pkl"
            _, metrics = train_and_save(
                self.df,
                output_path=str(model_path),
                model_type="logistic_regression",
                n_splits=3,
            )
            self.assertGreater(metrics["roc_auc"], 0.5)

            predictor = FraudPredictor(model_path=str(model_path))
            predictor.load_model()
            self.assertFalse(predictor.is_mock)

            sample_row = self.df.iloc[0]
            tx = {"time": float(sample_row["Time"]), "amount": float(sample_row["Amount"])}
            for i in range(1, 29):
                tx[f"v{i}"] = float(sample_row[f"V{i}"])

            pred = predictor.predict_single(tx)
            self.assertIn(pred["decision"], {"APPROVE", "REVIEW", "DECLINE"})
            exp = predictor.explain_prediction(tx, num_features=5)
            self.assertEqual(len(exp["top_features"]), 5)


if __name__ == "__main__":
    unittest.main()
