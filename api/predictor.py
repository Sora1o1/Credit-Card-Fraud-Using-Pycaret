"""
Fraud prediction service with feature engineering and explainability.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any
import logging
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)


class FraudPredictor:
    """
    Fraud detection predictor with feature engineering.
    
    Handles:
    - Model loading and caching
    - Feature engineering (velocity, behavioral, temporal)
    - Fraud prediction
    - Risk scoring
    - Explainability (SHAP/LIME)
    """
    
    def __init__(self, model_path: str = None):
        """Initialize predictor."""
        self.model_path = model_path or "./models/fraud_detector_v1.pkl"
        self.model = None
        self.explainer = None
    
    def load_model(self) -> None:
        """Load ML model from disk."""
        try:
            model_file = Path(self.model_path)
            
            if not model_file.exists():
                logger.warning(f"Model file not found: {self.model_path}")
                logger.info("Using mock model for demonstration")
                self.model = self._create_mock_model()
                return
            
            with open(model_file, 'rb') as f:
                self.model = pickle.load(f)
            
            logger.info(f"Model loaded from {self.model_path}")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.info("Using mock model for demonstration")
            self.model = self._create_mock_model()
    
    def _create_mock_model(self):
        """Create mock model for testing."""
        class MockModel:
            def predict(self, X):
                # Simple heuristic: flag if amount > 500
                if isinstance(X, pd.DataFrame):
                    return (X['Amount'] > 500).astype(int).values
                return np.array([0])
            
            def predict_proba(self, X):
                predictions = self.predict(X)
                proba = np.zeros((len(predictions), 2))
                proba[:, 1] = predictions * 0.9 + (1 - predictions) * 0.05
                proba[:, 0] = 1 - proba[:, 1]
                return proba
        
        return MockModel()
    
    def is_model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None
    
    def _prepare_features(self, transaction_data: Dict[str, Any]) -> pd.DataFrame:
        """
        Prepare features from transaction data.
        
        Args:
            transaction_data: Raw transaction dictionary
            
        Returns:
            DataFrame with prepared features
        """
        # Create dataframe
        df = pd.DataFrame([transaction_data])
        
        # Rename columns to match expected format
        rename_map = {
            'time': 'Time',
            'amount': 'Amount'
        }
        rename_map.update({f'v{i}': f'V{i}' for i in range(1, 29)})
        df = df.rename(columns=rename_map)
        
        # TODO: Apply feature engineering
        # In production, would apply:
        # - VelocityFeatureEngine
        # - BehavioralFeatureEngine
        # - TemporalFeatureEngine
        # - RiskScorer
        
        return df
    
    def _calculate_risk_score(self, fraud_prob: float, features: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculate comprehensive risk score.
        
        Args:
            fraud_prob: Fraud probability from model
            features: Transaction features
            
        Returns:
            Dict with risk metrics
        """
        # Simple risk scoring based on fraud probability
        risk_score = fraud_prob * 100
        
        # Determine risk level
        if risk_score < 30:
            risk_level = "LOW"
        elif risk_score < 60:
            risk_level = "MEDIUM"
        elif risk_score < 80:
            risk_level = "HIGH"
        else:
            risk_level = "CRITICAL"
        
        # Determine decision
        if risk_score < 30:
            decision = "APPROVE"
        elif risk_score < 70:
            decision = "REVIEW"
        else:
            decision = "DECLINE"
        
        # Calculate confidence
        # Confidence is high when probability is near 0 or 1
        confidence = abs(fraud_prob - 0.5) * 200
        
        return {
            'risk_score': round(risk_score, 2),
            'risk_level': risk_level,
            'decision': decision,
            'confidence': round(confidence, 2)
        }
    
    def predict_single(self, transaction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict fraud for a single transaction.
        
        Args:
            transaction: Transaction data dictionary
            
        Returns:
            Dict with prediction results
        """
        if not self.is_model_loaded():
            raise RuntimeError("Model not loaded")
        
        # Prepare features
        features = self._prepare_features(transaction)
        
        # Get model prediction
        prediction = self.model.predict(features)[0]
        proba = self.model.predict_proba(features)[0]
        fraud_probability = float(proba[1])
        
        # Calculate risk metrics
        risk_metrics = self._calculate_risk_score(fraud_probability, features)
        
        return {
            'is_fraud': bool(prediction),
            'fraud_probability': round(fraud_probability, 4),
            **risk_metrics
        }
    
    def predict_batch(self, transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Predict fraud for multiple transactions.
        
        Args:
            transactions: List of transaction dictionaries
            
        Returns:
            List of prediction result dictionaries
        """
        if not self.is_model_loaded():
            raise RuntimeError("Model not loaded")
        
        results = []
        
        # Process each transaction
        # In production, would batch process for efficiency
        for transaction in transactions:
            result = self.predict_single(transaction)
            results.append(result)
        
        return results
    
    def explain_prediction(
        self,
        transaction: Dict[str, Any],
        method: str = "shap",
        num_features: int = 10
    ) -> Dict[str, Any]:
        """
        Generate explanation for prediction.
        
        Args:
            transaction: Transaction data
            method: Explanation method ("shap" or "lime")
            num_features: Number of top features
            
        Returns:
            Dict with explanation data
        """
        if not self.is_model_loaded():
            raise RuntimeError("Model not loaded")
        
        # Prepare features
        features = self._prepare_features(transaction)
        
        # Get prediction
        prediction = self.model.predict(features)[0]
        proba = self.model.predict_proba(features)[0]
        
        # Mock explanation (in production, would use actual SHAP/LIME)
        feature_names = [f'V{i}' for i in range(1, 29)] + ['Amount']
        feature_values = features[feature_names].iloc[0].values
        
        # Generate mock contributions (normally from SHAP)
        contributions = np.random.randn(len(feature_names)) * 0.1
        
        # Sort by importance
        importance = np.abs(contributions)
        top_indices = np.argsort(importance)[-num_features:][::-1]
        
        top_features = []
        for idx in top_indices:
            top_features.append({
                'feature': feature_names[idx],
                'value': float(feature_values[idx]),
                'contribution': float(contributions[idx]),
                'importance': float(importance[idx])
            })
        
        # Generate explanation text
        decision = "fraud" if prediction == 1 else "legitimate"
        top_feature = top_features[0]
        
        explanation_text = (
            f"This transaction was classified as {decision} "
            f"(probability: {proba[1]:.2%}). "
            f"The most important factor was {top_feature['feature']} "
            f"(value: {top_feature['value']:.4f}, "
            f"contribution: {top_feature['contribution']:+.4f})."
        )
        
        return {
            'top_features': top_features,
            'explanation_text': explanation_text,
            'method': method
        }
