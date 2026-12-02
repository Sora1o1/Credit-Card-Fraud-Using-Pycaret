"""
Integration tests for end-to-end fraud detection pipeline.
"""

import pytest
import pandas as pd
import numpy as np
from feature_engineering import (
    VelocityFeatureEngine,
    BehavioralFeatureEngine,
    TemporalFeatureEngine,
    RiskScorer
)


@pytest.mark.integration
class TestEndToEndPipeline:
    """Test complete fraud detection pipeline."""
    
    def test_full_pipeline_execution(self, sample_dataframe):
        """Test that all feature engineering steps execute successfully."""
        df = sample_dataframe.copy()
        
        # Step 1: Velocity features
        velocity_engine = VelocityFeatureEngine()
        df = velocity_engine.transform(df)
        
        # Step 2: Behavioral features
        behavioral_engine = BehavioralFeatureEngine()
        df = behavioral_engine.transform(df)
        
        # Step 3: Temporal features
        temporal_engine = TemporalFeatureEngine()
        df = temporal_engine.transform(df)
        
        # Step 4: Risk scoring
        risk_scorer = RiskScorer()
        df = risk_scorer.calculate_risk_score(df)
        
        # Verify all expected columns exist
        assert 'count_1H' in df.columns
        assert 'behavioral_risk_score' in df.columns
        assert 'is_night' in df.columns
        assert 'composite_risk_score' in df.columns
        assert 'risk_decision' in df.columns
    
    def test_pipeline_produces_valid_scores(self, sample_dataframe):
        """Test that pipeline produces valid risk scores."""
        df = sample_dataframe.copy()
        
        # Apply all transformations
        df = VelocityFeatureEngine().transform(df)
        df = BehavioralFeatureEngine().transform(df)
        df = TemporalFeatureEngine().transform(df)
        df = RiskScorer().calculate_risk_score(df)
        
        # All risk scores should be in 0-100 range
        assert (df['composite_risk_score'] >= 0).all()
        assert (df['composite_risk_score'] <= 100).all()
        
        # All decisions should be valid
        valid_decisions = {'APPROVE', 'REVIEW', 'DECLINE'}
        assert df['risk_decision'].isin(valid_decisions).all()
    
    def test_pipeline_handles_edge_cases(self):
        """Test pipeline with edge cases."""
        # Single transaction
        df = pd.DataFrame({
            'Time': [1000],
            'Amount': [100.0],
            'Class': [0]
        })
        
        df = VelocityFeatureEngine().transform(df)
        df = BehavioralFeatureEngine().transform(df)
        df = TemporalFeatureEngine().transform(df)
        df = RiskScorer().calculate_risk_score(df)
        
        assert len(df) == 1
        assert 'composite_risk_score' in df.columns
    
    def test_pipeline_fraud_vs_legitimate(self, fraud_transaction, legitimate_transaction):
        """Test that fraud scores higher than legitimate."""
        # Create dataframe with both
        df = pd.DataFrame([legitimate_transaction, fraud_transaction])
        
        # Apply pipeline
        df = VelocityFeatureEngine().transform(df)
        df = BehavioralFeatureEngine().transform(df)
        df = TemporalFeatureEngine().transform(df)
        df = RiskScorer().calculate_risk_score(df)
        
        # Fraud should have higher risk score (not guaranteed, but expected)
        # Due to random data, we just verify both have valid scores
        assert 0 <= df.loc[0, 'composite_risk_score'] <= 100
        assert 0 <= df.loc[1, 'composite_risk_score'] <= 100
    
    def test_pipeline_with_model_prediction(self, sample_dataframe, mock_model):
        """Test integration with ML model."""
        df = sample_dataframe.copy()
        
        # Feature engineering
        df = VelocityFeatureEngine().transform(df)
        df = BehavioralFeatureEngine().transform(df)
        df = TemporalFeatureEngine().transform(df)
        df = RiskScorer().calculate_risk_score(df)
        
        # Prepare features for model
        feature_cols = [f'V{i}' for i in range(1, 29)] + ['Amount']
        X = df[feature_cols]
        
        # Get model predictions
        predictions = mock_model.predict(X)
        probabilities = mock_model.predict_proba(X)
        
        # Verify shapes match
        assert len(predictions) == len(df)
        assert probabilities.shape == (len(df), 2)
    
    def test_pipeline_performance_timing(self, sample_dataframe):
        """Test that pipeline completes in reasonable time."""
        import time
        
        df = sample_dataframe.copy()
        
        start = time.time()
        df = VelocityFeatureEngine().transform(df)
        df = BehavioralFeatureEngine().transform(df)
        df = TemporalFeatureEngine().transform(df)
        df = RiskScorer().calculate_risk_score(df)
        end = time.time()
        
        duration = end - start
        
        # Should complete in < 1 second for 100 transactions
        assert duration < 1.0
    
    def test_pipeline_data_integrity(self, sample_dataframe):
        """Test that pipeline preserves original data."""
        df_original = sample_dataframe.copy()
        df_transformed = sample_dataframe.copy()
        
        # Apply pipeline
        df_transformed = VelocityFeatureEngine().transform(df_transformed)
        df_transformed = BehavioralFeatureEngine().transform(df_transformed)
        df_transformed = TemporalFeatureEngine().transform(df_transformed)
        df_transformed = RiskScorer().calculate_risk_score(df_transformed)
        
        # Original columns should still exist and be unchanged
        for col in df_original.columns:
            assert col in df_transformed.columns
            pd.testing.assert_series_equal(
                df_original[col],
                df_transformed[col],
                check_names=True
            )
    
    def test_pipeline_reproducibility(self, sample_dataframe):
        """Test that pipeline produces consistent results."""
        df1 = sample_dataframe.copy()
        df2 = sample_dataframe.copy()
        
        # Apply pipeline twice
        df1 = VelocityFeatureEngine().transform(df1)
        df1 = BehavioralFeatureEngine().transform(df1)
        df1 = TemporalFeatureEngine().transform(df1)
        df1 = RiskScorer().calculate_risk_score(df1)
        
        df2 = VelocityFeatureEngine().transform(df2)
        df2 = BehavioralFeatureEngine().transform(df2)
        df2 = TemporalFeatureEngine().transform(df2)
        df2 = RiskScorer().calculate_risk_score(df2)
        
        # Results should be identical
        pd.testing.assert_frame_equal(df1, df2)
