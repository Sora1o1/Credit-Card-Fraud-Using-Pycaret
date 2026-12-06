"""
Unit tests for explainability visualization and explainer wrappers.
"""

import sys
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from explainability.visualization import ExplanationVisualizer


class TestExplanationVisualizer(unittest.TestCase):
    """Test suite for ExplanationVisualizer."""

    def setUp(self):
        self.viz = ExplanationVisualizer(style="seaborn")
        self.shap_exp = {
            "fraud_probability": 0.85,
            "base_value": 0.02,
            "prediction_value": 0.85,
            "top_features": [
                {"feature": "V14", "value": -4.2, "shap_value": 0.42, "impact": "increases"},
                {"feature": "V17", "value": -2.8, "shap_value": 0.25, "impact": "increases"},
                {"feature": "Amount", "value": 12.0, "shap_value": -0.05, "impact": "decreases"},
            ],
        }
        self.lime_exp = {
            "fraud_probability": 0.82,
            "predicted_class": "Fraud",
            "model_confidence": 0.82,
            "feature_contributions": [
                {"description": "V14 <= -3.0", "weight": 0.35, "impact": "increases"},
                {"description": "Amount <= 50.0", "weight": -0.08, "impact": "decreases"},
            ],
        }

    def test_plot_global_importance(self):
        importance_df = pd.DataFrame(
            {"feature": ["V14", "V17", "V12", "Amount"], "importance": [0.45, 0.32, 0.21, 0.10]}
        )
        fig = self.viz.plot_global_importance(importance_df, top_n=3)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_lime_and_comparison_dashboard(self):
        fig_lime = self.viz.plot_lime_explanation(self.lime_exp)
        self.assertIsInstance(fig_lime, plt.Figure)
        plt.close(fig_lime)

        fig_cmp = self.viz.plot_comparison_dashboard(self.shap_exp, self.lime_exp)
        self.assertIsInstance(fig_cmp, plt.Figure)
        plt.close(fig_cmp)

    def test_plot_risk_distribution(self):
        scores = pd.Series([10.0, 15.0, 20.0, 75.0, 88.0, 92.0])
        labels = pd.Series([0, 0, 0, 1, 1, 1])
        fig = self.viz.plot_risk_distribution(scores, labels)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_create_explanation_report_contains_expected_sections(self):
        html = self.viz.create_explanation_report(self.shap_exp, self.lime_exp, "TXN_999")
        self.assertIn("TXN_999", html)
        self.assertIn("V14", html)
        self.assertIn("SHAP Explanation", html)
        self.assertIn("LIME Explanation", html)


if __name__ == "__main__":
    unittest.main()
