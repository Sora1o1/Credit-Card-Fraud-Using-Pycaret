"""
Risk Scoring Engine for Fraud Detection

Combines multiple signals into actionable risk scores and decision thresholds.

Business Impact:
- Provides interpretable risk levels for operations teams
- Enables tiered review processes (auto-approve, review, decline)
- Optimizes resource allocation (focus on high-risk cases)
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from enum import Enum


class RiskLevel(Enum):
    """Risk level categories for transaction triage."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RiskDecision(Enum):
    """Decision actions based on risk assessment."""
    APPROVE = "APPROVE"
    REVIEW = "REVIEW"
    DECLINE = "DECLINE"


class RiskScorer:
    """
    Comprehensive risk scoring system that combines multiple fraud signals.
    
    Scoring logic:
    - Velocity risks (rapid transactions)
    - Behavioral anomalies (unusual patterns)
    - Temporal risks (suspicious times)
    - Amount risks (unusual amounts)
    """
    
    def __init__(self, 
                 velocity_weight: float = 0.30,
                 behavioral_weight: float = 0.35,
                 temporal_weight: float = 0.20,
                 amount_weight: float = 0.15):
        """
        Initialize risk scorer with feature weights.
        
        Args:
            velocity_weight: Weight for velocity-based features
            behavioral_weight: Weight for behavioral features
            temporal_weight: Weight for temporal features
            amount_weight: Weight for amount-based features
            
        Note: Weights should sum to 1.0
        """
        weights_input = [velocity_weight, behavioral_weight, temporal_weight, amount_weight]
        if any(w < 0 for w in weights_input):
            raise ValueError("All risk weights must be non-negative")
        total_weight = sum(weights_input)
        if total_weight <= 0:
            raise ValueError("Sum of risk weights must be positive")
        
        # Normalize weights
        self.weights = {
            'velocity': velocity_weight / total_weight,
            'behavioral': behavioral_weight / total_weight,
            'temporal': temporal_weight / total_weight,
            'amount': amount_weight / total_weight
        }
        
        # Risk thresholds (can be tuned based on business requirements)
        self.risk_thresholds = {
            RiskLevel.LOW: (0, 30),
            RiskLevel.MEDIUM: (30, 60),
            RiskLevel.HIGH: (60, 80),
            RiskLevel.CRITICAL: (80, 100)
        }
        
        # Decision thresholds
        self.decision_thresholds = {
            'auto_approve': 30,  # Score < 30: Auto approve
            'manual_review': 70,  # 30 <= Score < 70: Manual review
            'auto_decline': 70  # Score >= 70: Auto decline
        }
    
    def calculate_risk_score(self, df: pd.DataFrame,
                            velocity_features: Optional[List[str]] = None,
                            behavioral_features: Optional[List[str]] = None,
                            temporal_features: Optional[List[str]] = None,
                            amount_features: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Calculate comprehensive risk scores for transactions.
        
        Args:
            df: DataFrame with engineered features
            velocity_features: List of velocity feature names
            behavioral_features: List of behavioral feature names
            temporal_features: List of temporal feature names
            amount_features: List of amount feature names
            
        Returns:
            DataFrame with risk scores and decisions
        """
        df = df.copy()
        if df.empty:
            return df
        
        # Calculate component scores
        df['velocity_risk'] = self._calculate_velocity_risk(df, velocity_features)
        df['behavioral_risk'] = self._calculate_behavioral_risk(df, behavioral_features)
        df['temporal_risk'] = self._calculate_temporal_risk(df, temporal_features)
        df['amount_risk'] = self._calculate_amount_risk(df, amount_features)
        
        # Composite risk score (weighted average)
        df['composite_risk_score'] = (
            df['velocity_risk'] * self.weights['velocity'] +
            df['behavioral_risk'] * self.weights['behavioral'] +
            df['temporal_risk'] * self.weights['temporal'] +
            df['amount_risk'] * self.weights['amount']
        ).clip(0, 100)
        
        # Assign risk levels
        df['risk_level'] = df['composite_risk_score'].apply(self._get_risk_level)
        
        # Assign decision recommendations
        df['risk_decision'] = df['composite_risk_score'].apply(self._get_decision)
        
        # Calculate confidence score
        df['decision_confidence'] = self._calculate_confidence(df)
        
        return df
    
    def _calculate_velocity_risk(self, df: pd.DataFrame, 
                                 features: Optional[List[str]]) -> pd.Series:
        """
        Calculate velocity-based risk score.
        
        High risk indicators:
        - Rapid-fire transactions
        - Velocity spikes
        - Unusual transaction frequency
        """
        if not features:
            # Default velocity features
            features = [
                'is_rapid_fire', 'is_velocity_spike_1H',
                'is_accelerating', 'velocity_ratio'
            ]
        
        # Filter to available features
        available_features = [f for f in features if f in df.columns]
        
        if not available_features:
            return pd.Series(0.0, index=df.index, dtype=float)
        
        # Normalize and combine
        risk_score = pd.Series(0.0, index=df.index, dtype=float)
        
        for feature in available_features:
            if feature in ['is_rapid_fire', 'is_velocity_spike_1H', 'is_accelerating']:
                # Binary flags: 0 or 100
                risk_score += df[feature] * 100
            elif feature == 'velocity_ratio':
                # Ratio > 2.0 is concerning
                risk_score += (df[feature].clip(0, 5) / 5) * 100
        
        # Average across features
        return (risk_score / len(available_features)).clip(0, 100)
    
    def _calculate_behavioral_risk(self, df: pd.DataFrame,
                                   features: Optional[List[str]]) -> pd.Series:
        """
        Calculate behavioral anomaly risk score.
        
        High risk indicators:
        - Large deviations from normal behavior
        - Multiple unusual patterns
        - Exceeds historical maximums
        """
        if not features:
            features = [
                'is_amount_outlier', 'exceeds_historical_max',
                'unusual_pattern_count', 'behavioral_risk_score'
            ]
        
        available_features = [f for f in features if f in df.columns]
        
        if not available_features:
            return pd.Series(0.0, index=df.index, dtype=float)
        
        # If behavioral_risk_score already exists, use it
        if 'behavioral_risk_score' in df.columns:
            return df['behavioral_risk_score'].astype(float).clip(0, 100)
        
        # Otherwise, calculate from components
        risk_score = pd.Series(0.0, index=df.index, dtype=float)
        
        for feature in available_features:
            if feature in ['is_amount_outlier', 'exceeds_historical_max']:
                risk_score += df[feature] * 100
            elif feature == 'unusual_pattern_count':
                # More unusual patterns = higher risk
                risk_score += (df[feature].clip(0, 5) / 5) * 100
        
        return (risk_score / len(available_features)).clip(0, 100)
    
    def _calculate_temporal_risk(self, df: pd.DataFrame,
                                features: Optional[List[str]]) -> pd.Series:
        """
        Calculate temporal risk score.
        
        High risk indicators:
        - Night transactions
        - Peak fraud hours
        - New accounts
        """
        if not features:
            features = [
                'is_night', 'is_peak_fraud_hour',
                'is_new_account', 'is_very_new_account'
            ]
        
        available_features = [f for f in features if f in df.columns]
        
        if not available_features:
            return pd.Series(0.0, index=df.index, dtype=float)
        
        risk_score = pd.Series(0.0, index=df.index, dtype=float)
        
        for feature in available_features:
            if feature == 'is_peak_fraud_hour':
                # Peak hours are highest risk
                risk_score += df[feature] * 100
            elif feature == 'is_very_new_account':
                # Very new accounts are high risk
                risk_score += df[feature] * 90
            elif feature in ['is_night', 'is_new_account']:
                # Moderate risk
                risk_score += df[feature] * 60
        
        return (risk_score / len(available_features)).clip(0, 100)
    
    def _calculate_amount_risk(self, df: pd.DataFrame,
                               features: Optional[List[str]]) -> pd.Series:
        """
        Calculate amount-based risk score.
        
        High risk indicators:
        - Very high amounts
        - Large deviations from user average
        """
        if not features:
            features = ['amount_z_score', 'amount_to_avg_ratio']
        
        available_features = [f for f in features if f in df.columns]
        
        if not available_features:
            return pd.Series(0.0, index=df.index, dtype=float)
        
        risk_score = pd.Series(0.0, index=df.index, dtype=float)
        
        for feature in available_features:
            if feature == 'amount_z_score':
                # Z-score > 3 is very unusual
                risk_score += (abs(df[feature]).clip(0, 5) / 5) * 100
            elif feature == 'amount_to_avg_ratio':
                # Ratio > 5x is suspicious
                risk_score += (df[feature].clip(0, 10) / 10) * 100
        
        return (risk_score / len(available_features)).clip(0, 100)
    
    def _get_risk_level(self, score: float) -> str:
        """Assign risk level based on score."""
        if pd.isna(score):
            return RiskLevel.LOW.value
        for level, (low, high) in self.risk_thresholds.items():
            if low <= score < high:
                return level.value
        return RiskLevel.CRITICAL.value
    
    def _get_decision(self, score: float) -> str:
        """Assign decision based on score."""
        if score < self.decision_thresholds['auto_approve']:
            return RiskDecision.APPROVE.value
        elif score < self.decision_thresholds['manual_review']:
            return RiskDecision.REVIEW.value
        else:
            return RiskDecision.DECLINE.value
    
    def _calculate_confidence(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate confidence in the risk decision.
        
        High confidence when:
        - Multiple risk signals agree
        - Score is far from decision boundaries
        """
        score = df['composite_risk_score']
        
        # Distance from nearest threshold
        distances = [
            abs(score - self.decision_thresholds['auto_approve']),
            abs(score - self.decision_thresholds['manual_review'])
        ]
        
        min_distance = pd.DataFrame(distances).min()
        
        # Confidence: 50-100% based on distance from thresholds
        confidence = 50 + (min_distance.clip(0, 50))
        
        return confidence.round(2)
    
    def get_risk_explanation(self, row: pd.Series) -> Dict[str, Any]:
        """
        Generate human-readable explanation for a transaction's risk score.
        
        Args:
            row: Transaction row with risk scores
            
        Returns:
            Dictionary with risk explanation
        """
        explanation = {
            'composite_score': row['composite_risk_score'],
            'risk_level': row['risk_level'],
            'decision': row['risk_decision'],
            'confidence': row['decision_confidence'],
            'risk_factors': []
        }
        
        # Identify contributing factors
        if row['velocity_risk'] > 60:
            explanation['risk_factors'].append({
                'category': 'Velocity',
                'score': row['velocity_risk'],
                'description': 'Unusual transaction frequency detected'
            })
        
        if row['behavioral_risk'] > 60:
            explanation['risk_factors'].append({
                'category': 'Behavioral',
                'score': row['behavioral_risk'],
                'description': 'Deviation from normal user behavior'
            })
        
        if row['temporal_risk'] > 60:
            explanation['risk_factors'].append({
                'category': 'Temporal',
                'score': row['temporal_risk'],
                'description': 'Transaction at unusual time'
            })
        
        if row['amount_risk'] > 60:
            explanation['risk_factors'].append({
                'category': 'Amount',
                'score': row['amount_risk'],
                'description': 'Unusual transaction amount'
            })
        
        # Sort by score (highest risk first)
        explanation['risk_factors'].sort(key=lambda x: x['score'], reverse=True)
        
        return explanation
    
    def set_decision_thresholds(self, approve_threshold: float, 
                               decline_threshold: float) -> None:
        """
        Update decision thresholds (for tuning based on business needs).
        
        Args:
            approve_threshold: Score below which to auto-approve
            decline_threshold: Score above which to auto-decline
        """
        if not (0 <= approve_threshold < decline_threshold <= 100):
            raise ValueError("Thresholds must satisfy 0 <= approve_threshold < decline_threshold <= 100")
        
        self.decision_thresholds = {
            'auto_approve': approve_threshold,
            'manual_review': decline_threshold,
            'auto_decline': decline_threshold
        }


# Example usage
if __name__ == "__main__":
    # Sample data with engineered features
    sample_data = pd.DataFrame({
        # Velocity features
        'is_rapid_fire': [0, 1, 0, 1],
        'is_velocity_spike_1H': [0, 1, 0, 0],
        'velocity_ratio': [1.0, 4.5, 1.2, 3.0],
        
        # Behavioral features
        'is_amount_outlier': [0, 1, 0, 1],
        'unusual_pattern_count': [0, 3, 1, 2],
        'behavioral_risk_score': [10, 85, 25, 60],
        
        # Temporal features
        'is_night': [0, 1, 0, 1],
        'is_peak_fraud_hour': [0, 1, 0, 0],
        'is_new_account': [0, 0, 1, 1],
        
        # Amount features
        'amount_z_score': [0.5, 4.2, 1.0, 3.5],
        'amount': [100, 5000, 200, 2500]
    })
    
    # Initialize risk scorer
    risk_scorer = RiskScorer()
    
    # Calculate risk scores
    result = risk_scorer.calculate_risk_score(sample_data)
    
    print("Risk Scoring Results:\n")
    print(result[['composite_risk_score', 'risk_level', 'risk_decision', 
                  'decision_confidence']].to_string())
    
    print("\n\nDetailed Risk Explanations:")
    for idx, row in result.iterrows():
        print(f"\n--- Transaction {idx + 1} ---")
        explanation = risk_scorer.get_risk_explanation(row)
        print(f"Risk Score: {explanation['composite_score']:.1f}/100")
        print(f"Level: {explanation['risk_level']}")
        print(f"Decision: {explanation['decision']}")
        print(f"Confidence: {explanation['confidence']:.1f}%")
        
        if explanation['risk_factors']:
            print("\nTop Risk Factors:")
            for factor in explanation['risk_factors']:
                print(f"  - {factor['category']}: {factor['description']} "
                      f"(score: {factor['score']:.1f})")
