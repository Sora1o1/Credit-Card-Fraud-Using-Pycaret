"""
Unit tests for risk scoring system.
"""

import pytest
import pandas as pd
import numpy as np
from feature_engineering.risk_scoring import RiskScorer


@pytest.mark.unit
class TestRiskScorer:
    """Test suite for RiskScorer."""
    
    def test_initialization_default(self):
        """Test initialization with default weights."""
        scorer = RiskScorer()
        assert scorer.velocity_weight == 0.4
        assert scorer.behavioral_weight == 0.3
        assert scorer.temporal_weight == 0.3
    
    def test_initialization_custom_weights(self):
        """Test initialization with custom weights."""
        scorer = RiskScorer(
            velocity_weight=0.5,
            behavioral_weight=0.3,
            temporal_weight=0.2
        )
        assert scorer.velocity_weight == 0.5
        assert scorer.behavioral_weight == 0.3
        assert scorer.temporal_weight == 0.2
    
    def test_initialization_weights_sum_validation(self):
        """Test that weights must sum to 1.0."""
        with pytest.raises(ValueError):
            RiskScorer(velocity_weight=0.5, behavioral_weight=0.5, temporal_weight=0.5)
    
    def test_normalize_score(self):
        """Test score normalization to 0-100 range."""
        scorer = RiskScorer()
        
        assert scorer._normalize_score(0) == 0
        assert scorer._normalize_score(100) == 100
        assert scorer._normalize_score(50) == 50
    
    def test_normalize_score_clipping(self):
        """Test that scores are clipped to 0-100."""
        scorer = RiskScorer()
        
        assert scorer._normalize_score(-10) == 0
        assert scorer._normalize_score(150) == 100
    
    def test_assign_risk_level_low(self):
        """Test risk level assignment for low risk."""
        scorer = RiskScorer()
        level = scorer._assign_risk_level(25)
        assert level == 'LOW'
    
    def test_assign_risk_level_medium(self):
        """Test risk level assignment for medium risk."""
        scorer = RiskScorer()
        level = scorer._assign_risk_level(50)
        assert level == 'MEDIUM'
    
    def test_assign_risk_level_high(self):
        """Test risk level assignment for high risk."""
        scorer = RiskScorer()
        level = scorer._assign_risk_level(75)
        assert level == 'HIGH'
    
    def test_assign_risk_level_critical(self):
        """Test risk level assignment for critical risk."""
        scorer = RiskScorer()
        level = scorer._assign_risk_level(90)
        assert level == 'CRITICAL'
    
    def test_make_decision_approve(self):
        """Test decision making for low risk."""
        scorer = RiskScorer()
        decision = scorer._make_decision(20)
        assert decision == 'APPROVE'
    
    def test_make_decision_review(self):
        """Test decision making for medium risk."""
        scorer = RiskScorer()
        decision = scorer._make_decision(50)
        assert decision == 'REVIEW'
    
    def test_make_decision_decline(self):
        """Test decision making for high risk."""
        scorer = RiskScorer()
        decision = scorer._make_decision(80)
        assert decision == 'DECLINE'
    
    def test_calculate_composite_score(self):
        """Test composite score calculation."""
        scorer = RiskScorer(
            velocity_weight=0.4,
            behavioral_weight=0.3,
            temporal_weight=0.3
        )
        
        score = scorer._calculate_composite_score(
            velocity_score=80,
            behavioral_score=60,
            temporal_score=40
        )
        
        expected = 0.4 * 80 + 0.3 * 60 + 0.3 * 40
        assert score == pytest.approx(expected)
    
    def test_calculate_risk_score_basic(self):
        """Test basic risk score calculation."""
        df = pd.DataFrame({
            'count_1H': [10, 2, 15],
            'velocity_ratio': [2.5, 0.8, 3.0],
            'behavioral_risk_score': [60, 20, 80],
            'is_night': [True, False, True],
            'is_new_account': [False, False, True]
        })
        
        scorer = RiskScorer()
        result = scorer.calculate_risk_score(df)
        
        # Check new columns exist
        assert 'composite_risk_score' in result.columns
        assert 'risk_level' in result.columns
        assert 'risk_decision' in result.columns
        assert 'decision_confidence' in result.columns
    
    def test_calculate_risk_score_values_in_range(self):
        """Test that risk scores are in valid range."""
        df = pd.DataFrame({
            'count_1H': [10],
            'velocity_ratio': [2.5],
            'behavioral_risk_score': [60],
            'is_night': [True],
            'is_new_account': [False]
        })
        
        scorer = RiskScorer()
        result = scorer.calculate_risk_score(df)
        
        risk_score = result.loc[0, 'composite_risk_score']
        assert 0 <= risk_score <= 100
        
        confidence = result.loc[0, 'decision_confidence']
        assert 0 <= confidence <= 100
    
    def test_calculate_risk_score_high_velocity(self):
        """Test that high velocity increases risk score."""
        df = pd.DataFrame({
            'count_1H': [20, 2],  # High vs low velocity
            'velocity_ratio': [3.0, 0.5],
            'behavioral_risk_score': [50, 50],
            'is_night': [False, False],
            'is_new_account': [False, False]
        })
        
        scorer = RiskScorer()
        result = scorer.calculate_risk_score(df)
        
        # High velocity transaction should have higher risk
        assert result.loc[0, 'composite_risk_score'] > result.loc[1, 'composite_risk_score']
    
    def test_calculate_risk_score_night_transaction(self):
        """Test that night transactions increase risk."""
        df = pd.DataFrame({
            'count_1H': [5, 5],
            'velocity_ratio': [1.0, 1.0],
            'behavioral_risk_score': [30, 30],
            'is_night': [True, False],  # Night vs day
            'is_new_account': [False, False]
        })
        
        scorer = RiskScorer()
        result = scorer.calculate_risk_score(df)
        
        # Night transaction should have higher risk
        assert result.loc[0, 'composite_risk_score'] > result.loc[1, 'composite_risk_score']
    
    def test_calculate_risk_score_new_account(self):
        """Test that new accounts increase risk."""
        df = pd.DataFrame({
            'count_1H': [5, 5],
            'velocity_ratio': [1.0, 1.0],
            'behavioral_risk_score': [30, 30],
            'is_night': [False, False],
            'is_new_account': [True, False]  # New vs established
        })
        
        scorer = RiskScorer()
        result = scorer.calculate_risk_score(df)
        
        # New account should have higher risk
        assert result.loc[0, 'composite_risk_score'] > result.loc[1, 'composite_risk_score']
    
    def test_calculate_risk_score_preserves_original(self):
        """Test that original columns are preserved."""
        df = pd.DataFrame({
            'Time': [1000],
            'Amount': [100],
            'count_1H': [5],
            'velocity_ratio': [1.0],
            'behavioral_risk_score': [30],
            'is_night': [False],
            'is_new_account': [False]
        })
        
        scorer = RiskScorer()
        result = scorer.calculate_risk_score(df)
        
        for col in df.columns:
            assert col in result.columns
    
    def test_risk_level_decision_consistency(self):
        """Test that risk level and decision are consistent."""
        df = pd.DataFrame({
            'count_1H': [1, 10, 20],
            'velocity_ratio': [0.5, 2.0, 3.5],
            'behavioral_risk_score': [10, 50, 90],
            'is_night': [False, False, True],
            'is_new_account': [False, False, True]
        })
        
        scorer = RiskScorer()
        result = scorer.calculate_risk_score(df)
        
        for idx, row in result.iterrows():
            level = row['risk_level']
            decision = row['risk_decision']
            
            # Verify consistency
            if level == 'LOW':
                assert decision == 'APPROVE'
            elif level in ['MEDIUM', 'HIGH']:
                assert decision in ['REVIEW', 'DECLINE']
            elif level == 'CRITICAL':
                assert decision == 'DECLINE'
    
    def test_empty_dataframe(self):
        """Test handling of empty dataframe."""
        df = pd.DataFrame(columns=[
            'count_1H', 'velocity_ratio', 'behavioral_risk_score',
            'is_night', 'is_new_account'
        ])
        
        scorer = RiskScorer()
        result = scorer.calculate_risk_score(df)
        
        assert len(result) == 0
        assert 'composite_risk_score' in result.columns
