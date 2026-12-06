"""
Unit tests for the reproducible ML training and evaluation pipeline.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.training import (
    FEATURE_COLUMNS,
    TransactionPreprocessor,
    build_pipeline,
    evaluate_cross_validation,
    find_optimal_threshold,
    generate_synthetic_fraud_data,
    train_and_save,
)


class TestTrainingPipeline(unittest.TestCase):
    """Test suite for src.training."""

    def setUp(self):
        self.df = generate_synthetic_fraud_data(n_samples=400, fraud_ratio=0.05, random_state=42)

    def test_synthetic_data_schema_and_imbalance(self):
        self.assertEqual(list(self.df.columns), FEATURE_COLUMNS + ["Class"])
        self.assertEqual(len(self.df), 400)
        self.assertGreater(self.df["Class"].sum(), 0)
        self.assertLess(self.df["Class"].mean(), 0.2)

    def test_preprocessor_adds_derived_features(self):
        prep = TransactionPreprocessor()
        transformed = prep.fit_transform(self.df[FEATURE_COLUMNS])
        self.assertEqual(transformed.shape, (400, len(FEATURE_COLUMNS) + 3))
        self.assertFalse(np.isnan(transformed).any())

    def test_find_optimal_threshold(self):
        y_true = np.array([0, 0, 0, 1, 1])
        y_probs = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
        threshold = find_optimal_threshold(y_true, y_probs)
        self.assertGreaterEqual(threshold, 0.3)
        self.assertLessEqual(threshold, 0.9)

    def test_cross_validation_returns_valid_metrics(self):
        metrics = evaluate_cross_validation(
            self.df, model_type="logistic_regression", n_splits=3, random_state=42
        )
        for key in ["precision", "recall", "f1_score", "pr_auc", "roc_auc", "confusion_matrix"]:
            self.assertIn(key, metrics)
        self.assertGreater(metrics["roc_auc"], 0.6)
        cm = metrics["confusion_matrix"]
        self.assertEqual(cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"], len(self.df))

    def test_train_and_save_persists_loadable_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "fraud_model.pkl"
            pipeline, metrics = train_and_save(
                self.df,
                output_path=str(model_path),
                model_type="logistic_regression",
                n_splits=3,
            )
            self.assertTrue(model_path.exists())
            metrics_path = model_path.with_suffix(".metrics.json")
            self.assertTrue(metrics_path.exists())

            loaded_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded_metrics["n_samples"], len(self.df))
            preds = pipeline.predict_proba(self.df[FEATURE_COLUMNS].head(5))
            self.assertEqual(preds.shape, (5, 2))

    def test_unsupported_model_raises(self):
        with self.assertRaises(ValueError):
            build_pipeline(model_type="unknown_model")


if __name__ == "__main__":
    unittest.main()
