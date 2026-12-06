"""
Unit tests for risk scoring system.
"""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from feature_engineering.risk_scoring import RiskDecision, RiskLevel, RiskScorer


class TestRiskScorer(unittest.TestCase):
    """Test suite for RiskScorer."""

    def test_initialization_default_and_normalization(self):
        scorer = RiskScorer()
        self.assertAlmostEqual(sum(scorer.weights.values()), 1.0)
        self.assertAlmostEqual(scorer.weights["velocity"], 0.30)

        custom = RiskScorer(velocity_weight=2.0, behavioral_weight=2.0, temporal_weight=1.0, amount_weight=1.0)
        self.assertAlmostEqual(sum(custom.weights.values()), 1.0)
        self.assertAlmostEqual(custom.weights["velocity"], 2.0 / 6.0)

    def test_invalid_weights_raise_value_error(self):
        with self.assertRaises(ValueError):
            RiskScorer(velocity_weight=-0.1)
        with self.assertRaises(ValueError):
            RiskScorer(velocity_weight=0.0, behavioral_weight=0.0, temporal_weight=0.0, amount_weight=0.0)

    def test_risk_levels_and_decisions(self):
        scorer = RiskScorer()
        self.assertEqual(scorer._get_risk_level(15), RiskLevel.LOW.value)
        self.assertEqual(scorer._get_risk_level(45), RiskLevel.MEDIUM.value)
        self.assertEqual(scorer._get_risk_level(70), RiskLevel.HIGH.value)
        self.assertEqual(scorer._get_risk_level(95), RiskLevel.CRITICAL.value)
        self.assertEqual(scorer._get_risk_level(100), RiskLevel.CRITICAL.value)

        self.assertEqual(scorer._get_decision(15), RiskDecision.APPROVE.value)
        self.assertEqual(scorer._get_decision(50), RiskDecision.REVIEW.value)
        self.assertEqual(scorer._get_decision(80), RiskDecision.DECLINE.value)

    def test_calculate_risk_score_and_explanation(self):
        df = pd.DataFrame(
            {
                "is_rapid_fire": [0, 1],
                "is_velocity_spike_1H": [0, 1],
                "velocity_ratio": [0.5, 4.0],
                "behavioral_risk_score": [10.0, 90.0],
                "is_night": [0, 1],
                "is_peak_fraud_hour": [0, 1],
                "amount_z_score": [0.2, 4.5],
            }
        )
        scorer = RiskScorer()
        result = scorer.calculate_risk_score(df)

        self.assertLess(result.loc[0, "composite_risk_score"], result.loc[1, "composite_risk_score"])
        self.assertEqual(result.loc[0, "risk_decision"], "APPROVE")
        self.assertEqual(result.loc[1, "risk_decision"], "DECLINE")

        explanation = scorer.get_risk_explanation(result.iloc[1])
        self.assertGreater(len(explanation["risk_factors"]), 0)
        self.assertIn("decision", explanation)

    def test_set_decision_thresholds_validation(self):
        scorer = RiskScorer()
        scorer.set_decision_thresholds(25, 75)
        self.assertEqual(scorer._get_decision(20), "APPROVE")
        self.assertEqual(scorer._get_decision(50), "REVIEW")
        self.assertEqual(scorer._get_decision(80), "DECLINE")

        with self.assertRaises(ValueError):
            scorer.set_decision_thresholds(80, 60)

    def test_empty_dataframe(self):
        scorer = RiskScorer()
        empty = pd.DataFrame()
        self.assertTrue(scorer.calculate_risk_score(empty).empty)


if __name__ == "__main__":
    unittest.main()
