"""
Advanced Feature Engineering for Credit Card Fraud Detection

This module provides sophisticated feature engineering capabilities that go
beyond basic data preprocessing, including:
- Velocity features (transaction frequency patterns)
- Behavioral analysis (deviation from normal user patterns)
- Temporal patterns (time-based anomalies)
- Risk scoring (amount-based and merchant-based risk)
"""

from .velocity_features import VelocityFeatureEngine
from .behavioral_features import BehavioralFeatureEngine
from .temporal_features import TemporalFeatureEngine
from .risk_scoring import RiskScorer

__version__ = "1.0.0"
__all__ = [
    "VelocityFeatureEngine",
    "BehavioralFeatureEngine", 
    "TemporalFeatureEngine",
    "RiskScorer"
]
