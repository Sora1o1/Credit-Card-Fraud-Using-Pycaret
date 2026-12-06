"""
Fraud prediction service with deterministic model attribution explanations.
"""

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from api.config import settings

logger = logging.getLogger(__name__)

MODEL_FEATURE_COLUMNS: List[str] = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


class FraudPredictor:
    """
    Fraud detection predictor with risk scoring and deterministic explanations.
    """

    def __init__(self, model_path: Optional[str] = None, threshold: Optional[float] = None):
        """Initialize predictor."""
        self.model_path = model_path or settings.model_path
        self.threshold = settings.model_threshold if threshold is None else float(threshold)
        self.model = None
        self.is_mock = False

    def load_model(self) -> None:
        """Load ML model from disk, falling back to a deterministic baseline if missing."""
        model_file = Path(self.model_path)
        if not model_file.exists():
            logger.warning(f"Model file not found: {self.model_path}")
            logger.info("Using deterministic fallback baseline model for demonstration")
            self.model = self._create_mock_model()
            self.is_mock = True
            return

        try:
            try:
                self.model = joblib.load(model_file)
            except Exception:
                with open(model_file, "rb") as f:
                    self.model = pickle.load(f)
            self.is_mock = False
            logger.info(f"Model loaded from {self.model_path}")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.info("Using deterministic fallback baseline model for demonstration")
            self.model = self._create_mock_model()
            self.is_mock = True

    def _create_mock_model(self):
        """Create deterministic heuristic baseline model when no artifact is present."""

        class HeuristicBaselineModel:
            def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
                if not isinstance(X, pd.DataFrame):
                    X = pd.DataFrame(X, columns=MODEL_FEATURE_COLUMNS)
                amount = X["Amount"].astype(float).values
                v_cols = [f"V{i}" for i in range(1, 29)]
                v_norm = np.sqrt(np.mean(np.square(X[v_cols].astype(float).values), axis=1))
                logit = -2.8 + 0.0035 * np.minimum(amount, 2500.0) + 0.45 * np.minimum(v_norm, 6.0)
                prob_fraud = 1.0 / (1.0 + np.exp(-logit))
                prob_fraud = np.clip(prob_fraud, 0.01, 0.99)
                return np.column_stack([1.0 - prob_fraud, prob_fraud])

            def predict(self, X: pd.DataFrame) -> np.ndarray:
                probs = self.predict_proba(X)[:, 1]
                return (probs >= 0.5).astype(int)

        return HeuristicBaselineModel()

    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None

    def _prepare_features(self, transaction_data: Dict[str, Any]) -> pd.DataFrame:
        """Normalize incoming payload keys into canonical model feature columns."""
        df = pd.DataFrame([transaction_data])
        rename_map = {"time": "Time", "amount": "Amount"}
        rename_map.update({f"v{i}": f"V{i}" for i in range(1, 29)})
        df = df.rename(columns=rename_map)

        for col in MODEL_FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = 0.0

        return df[MODEL_FEATURE_COLUMNS].astype(float)

    def _calculate_risk_score(self, fraud_prob: float) -> Dict[str, Any]:
        """Convert fraud probability into risk score, level, decision, and confidence."""
        risk_score = float(np.clip(fraud_prob * 100.0, 0.0, 100.0))

        if risk_score < 30:
            risk_level = "LOW"
        elif risk_score < 60:
            risk_level = "MEDIUM"
        elif risk_score < 80:
            risk_level = "HIGH"
        else:
            risk_level = "CRITICAL"

        if risk_score < 30:
            decision = "APPROVE"
        elif risk_score < self.threshold * 100.0:
            decision = "REVIEW"
        else:
            decision = "DECLINE"

        confidence = abs(fraud_prob - 0.5) * 200.0

        return {
            "risk_score": round(risk_score, 2),
            "risk_level": risk_level,
            "decision": decision,
            "confidence": round(confidence, 2),
        }

    def predict_single(self, transaction: Dict[str, Any]) -> Dict[str, Any]:
        """Predict fraud for a single transaction."""
        if not self.is_model_loaded():
            raise RuntimeError("Model not loaded")

        features = self._prepare_features(transaction)
        proba = self.model.predict_proba(features)[0]
        fraud_probability = float(proba[1])
        is_fraud = bool(fraud_probability >= self.threshold)
        risk_metrics = self._calculate_risk_score(fraud_probability)

        return {
            "is_fraud": is_fraud,
            "fraud_probability": round(fraud_probability, 4),
            **risk_metrics,
        }

    def predict_batch(self, transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Predict fraud for a batch of transactions."""
        if not self.is_model_loaded():
            raise RuntimeError("Model not loaded")
        if not transactions:
            return []

        frames = [self._prepare_features(txn) for txn in transactions]
        batch_df = pd.concat(frames, ignore_index=True)
        probas = self.model.predict_proba(batch_df)[:, 1]

        results = []
        for fraud_prob in probas:
            prob_val = float(fraud_prob)
            results.append(
                {
                    "is_fraud": bool(prob_val >= self.threshold),
                    "fraud_probability": round(prob_val, 4),
                    **self._calculate_risk_score(prob_val),
                }
            )
        return results

    def _compute_local_attributions(self, features: pd.DataFrame) -> np.ndarray:
        """
        Compute deterministic local feature attributions via baseline perturbation.

        Measures how replacing each feature with a neutral reference value (0.0 for
        PCA components, 50.0 for Amount, current value for Time) changes the predicted
        fraud probability.
        """
        base_prob = float(self.model.predict_proba(features)[0, 1])
        feature_names = list(features.columns)
        contributions = np.zeros(len(feature_names), dtype=float)
        neutral_defaults = {"Amount": 50.0, "Time": float(features["Time"].iloc[0])}

        for idx, col in enumerate(feature_names):
            baseline_val = neutral_defaults.get(col, 0.0)
            if float(features[col].iloc[0]) == baseline_val:
                continue
            perturbed = features.copy()
            perturbed[col] = baseline_val
            perturbed_prob = float(self.model.predict_proba(perturbed)[0, 1])
            contributions[idx] = base_prob - perturbed_prob

        return contributions

    def explain_prediction(
        self,
        transaction: Dict[str, Any],
        method: str = "shap",
        num_features: int = 10,
    ) -> Dict[str, Any]:
        """Generate deterministic local feature attribution explanation for a prediction."""
        if not self.is_model_loaded():
            raise RuntimeError("Model not loaded")

        features = self._prepare_features(transaction)
        proba = self.model.predict_proba(features)[0]
        fraud_prob = float(proba[1])
        is_fraud = fraud_prob >= self.threshold

        contributions = self._compute_local_attributions(features)
        feature_names = list(features.columns)
        feature_values = features.iloc[0].values

        importance = np.abs(contributions)
        max_importance = float(np.max(importance)) if len(importance) > 0 else 0.0
        normalized_importance = importance / max_importance if max_importance > 0 else importance
        top_indices = np.argsort(importance)[-num_features:][::-1]

        top_features = []
        for idx in top_indices:
            top_features.append(
                {
                    "feature": feature_names[idx],
                    "value": round(float(feature_values[idx]), 6),
                    "contribution": round(float(contributions[idx]), 6),
                    "importance": round(float(normalized_importance[idx]), 4),
                }
            )

        decision_label = "fraud" if is_fraud else "legitimate"
        top_feature = top_features[0]
        explanation_text = (
            f"This transaction was classified as {decision_label} "
            f"(probability: {fraud_prob:.2%}). "
            f"The most influential feature was {top_feature['feature']} "
            f"(value: {top_feature['value']:.4f}, "
            f"contribution: {top_feature['contribution']:+.4f})."
        )

        return {
            "top_features": top_features,
            "explanation_text": explanation_text,
            "method": method,
        }
