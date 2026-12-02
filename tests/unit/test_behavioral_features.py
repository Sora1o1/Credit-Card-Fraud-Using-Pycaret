"""
Unit tests for behavioral feature engineering.
"""

import pytest
import pandas as pd
import numpy as np
from feature_engineering.behavioral_features import BehavioralFeatureEngine


@pytest.mark.unit
class TestBehavioralFeatureEngine:
    """Test suite for BehavioralFeatureEngine."""
    
    def test_initialization_default(self):
        """Test engine initialization with defaults."""
        engine = BehavioralFeatureEngine()
        assert engine.lookback_days == 30
        assert engine.min_transactions == 5
    
    def test_initialization_custom(self):
        """Test engine initialization with custom parameters."""
        engine = BehavioralFeatureEngine(lookback_days=60, min_transactions=10)
        assert engine.lookback_days == 60
        assert engine.min_transactions == 10
    
    def test_calculate_z_score_normal(self):
        """Test z-score calculation for normal distribution."""
        engine = BehavioralFeatureEngine()
        values = [100, 200, 150, 180, 220]
        current = 190
        
        z_score = engine._calculate_z_score(current, values)
        
        # Should be close to 0 since current is near mean
        assert abs(z_score) < 1.0
    
    def test_calculate_z_score_outlier(self):
        """Test z-score calculation for outlier."""
        engine = BehavioralFeatureEngine()
        values = [100, 110, 105, 115, 108]
        current = 500  # Clear outlier
        
        z_score = engine._calculate_z_score(current, values)
        
        # Should be large positive value
        assert z_score > 3.0
    
    def test_calculate_z_score_insufficient_data(self):
        """Test z-score with insufficient historical data."""
        engine = BehavioralFeatureEngine()
        values = [100]
        current = 200
        
        z_score = engine._calculate_z_score(current, values)
        
        # Should return 0 when insufficient data
        assert z_score == 0.0
    
    def test_calculate_z_score_zero_std(self):
        """Test z-score when std deviation is zero."""
        engine = BehavioralFeatureEngine()
        values = [100, 100, 100, 100]
        current = 100
        
        z_score = engine._calculate_z_score(current, values)
        
        # Should return 0 when no variation
        assert z_score == 0.0
    
    def test_is_amount_outlier_true(self):
        """Test outlier detection for clear outlier."""
        engine = BehavioralFeatureEngine()
        
        # Z-score > 3 should be outlier
        assert engine._is_amount_outlier(5.0) is True
    
    def test_is_amount_outlier_false(self):
        """Test outlier detection for normal value."""
        engine = BehavioralFeatureEngine()
        
        # Z-score < 3 should not be outlier
        assert engine._is_amount_outlier(1.5) is False
    
    def test_calculate_behavioral_risk_score(self):
        """Test behavioral risk score calculation."""
        engine = BehavioralFeatureEngine()
        
        # High z-score and large deviation should give high risk
        risk = engine._calculate_behavioral_risk_score(
            z_score=4.0,
            deviation_ratio=5.0,
            unusual_count=3
        )
        
        assert 0 <= risk <= 100
        assert risk > 50  # Should be high risk
    
    def test_calculate_behavioral_risk_score_low(self):
        """Test behavioral risk score for low risk."""
        engine = BehavioralFeatureEngine()
        
        # Low values should give low risk
        risk = engine._calculate_behavioral_risk_score(
            z_score=0.5,
            deviation_ratio=1.1,
            unusual_count=0
        )
        
        assert 0 <= risk <= 100
        assert risk < 30  # Should be low risk
    
    def test_transform_basic(self):
        """Test basic transform functionality."""
        df = pd.DataFrame({
            'Time': range(0, 10000, 1000),
            'Amount': [100, 110, 105, 115, 108, 112, 300, 109, 111, 107]
        })
        
        engine = BehavioralFeatureEngine(min_transactions=3)
        result = engine.transform(df)
        
        # Check new columns exist
        assert 'amount_z_score' in result.columns
        assert 'amount_to_avg_ratio' in result.columns
        assert 'is_amount_outlier' in result.columns
        assert 'behavioral_risk_score' in result.columns
        assert 'unusual_pattern_count' in result.columns
    
    def test_transform_detects_outlier(self):
        """Test that transform correctly identifies outliers."""
        df = pd.DataFrame({
            'Time': range(0, 10000, 1000),
            'Amount': [100, 110, 105, 115, 108, 112, 1000, 109, 111, 107]
        })
        
        engine = BehavioralFeatureEngine(min_transactions=3)
        result = engine.transform(df)
        
        # Transaction at index 6 (amount=1000) should be outlier
        assert result.loc[6, 'is_amount_outlier'] == True
        assert result.loc[6, 'behavioral_risk_score'] > 50
    
    def test_transform_preserves_original(self):
        """Test that original columns are preserved."""
        df = pd.DataFrame({
            'Time': [0, 1000, 2000],
            'Amount': [100, 150, 200],
            'V1': [1.0, 2.0, 3.0]
        })
        
        engine = BehavioralFeatureEngine()
        result = engine.transform(df)
        
        for col in df.columns:
            assert col in result.columns
    
    def test_fit_transform_equivalence(self):
        """Test that fit_transform equals transform."""
        df = pd.DataFrame({
            'Time': range(0, 5000, 1000),
            'Amount': [100, 150, 120, 180, 140]
        })
        
        engine1 = BehavioralFeatureEngine()
        engine2 = BehavioralFeatureEngine()
        
        result1 = engine1.fit_transform(df)
        result2 = engine2.transform(df)
        
        pd.testing.assert_frame_equal(result1, result2)
    
    def test_empty_dataframe(self):
        """Test handling of empty dataframe."""
        engine = BehavioralFeatureEngine()
        df = pd.DataFrame(columns=['Time', 'Amount'])
        result = engine.transform(df)
        
        assert len(result) == 0
        assert 'amount_z_score' in result.columns
    
    def test_single_transaction(self):
        """Test handling of single transaction (no history)."""
        df = pd.DataFrame({
            'Time': [1000],
            'Amount': [100]
        })
        
        engine = BehavioralFeatureEngine()
        result = engine.transform(df)
        
        # Should not crash, features should be default values
        assert result.loc[0, 'amount_z_score'] == 0.0
        assert result.loc[0, 'behavioral_risk_score'] >= 0
    
    def test_unusual_pattern_count(self):
        """Test counting of unusual patterns."""
        df = pd.DataFrame({
            'Time': range(0, 10000, 1000),
            'Amount': [100] * 9 + [1000]  # Last one very different
        })
        
        engine = BehavioralFeatureEngine(min_transactions=3)
        result = engine.transform(df)
        
        # Last transaction should have unusual patterns
        assert result.loc[9, 'unusual_pattern_count'] > 0
