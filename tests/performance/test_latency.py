"""
Performance tests for feature pipeline and API predictor latency/throughput.
"""

import sys
import time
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


class TestLatencyPerformance(unittest.TestCase):
    """Latency and throughput verification tests."""

    def test_single_transaction_prediction_latency(self):
        predictor = FraudPredictor(model_path="./nonexistent_model.pkl")
        predictor.load_model()

        tx = {"time": 1000.0, "amount": 150.0, **{f"v{i}": 0.1 for i in range(1, 29)}}
        _ = predictor.predict_single(tx)  # Warm-up

        times_ms = []
        for _ in range(50):
            start = time.perf_counter()
            predictor.predict_single(tx)
            times_ms.append((time.perf_counter() - start) * 1000.0)

        p95 = float(np.percentile(times_ms, 95))
        self.assertLess(p95, 50.0, f"P95 single prediction latency {p95:.2f}ms exceeded 50ms")

    def test_batch_feature_engineering_throughput(self):
        n_rows = 500
        df = pd.DataFrame(
            {
                "user_id": [f"u_{i % 20}" for i in range(n_rows)],
                "timestamp": pd.date_range("2024-01-01", periods=n_rows, freq="1min"),
                "amount": np.random.default_rng(42).lognormal(4, 1, n_rows),
            }
        )

        start = time.perf_counter()
        df = VelocityFeatureEngine(windows=["1H", "24H"]).fit_transform(df)
        df = BehavioralFeatureEngine(min_transactions=3).fit_transform(df)
        df = TemporalFeatureEngine().transform(df)
        df = RiskScorer().calculate_risk_score(df)
        duration = time.perf_counter() - start

        self.assertEqual(len(df), n_rows)
        self.assertLess(duration, 10.0, f"Feature pipeline took {duration:.2f}s for {n_rows} rows")


if __name__ == "__main__":
    unittest.main()
