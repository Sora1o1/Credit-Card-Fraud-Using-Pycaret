"""
Unit tests for velocity feature engineering.
"""

import pytest
import pandas as pd
import numpy as np
from feature_engineering.velocity_features import VelocityFeatureEngine


@pytest.mark.unit
class TestVelocityFeatureEngine:
    """Test suite for VelocityFeatureEngine."""
    
    def test_initialization(self):
        """Test engine initialization with default parameters."""
        engine = VelocityFeatureEngine()
        assert engine.windows == [3600, 21600, 86400]
        assert engine.rapid_fire_threshold == 300
    
    def test_initialization_custom_params(self):
        """Test engine initialization with custom parameters."""
        engine = VelocityFeatureEngine(
            windows=[1800, 3600],
            rapid_fire_threshold=120
        )
        assert engine.windows == [1800, 3600]
        assert engine.rapid_fire_threshold == 120
    
    def test_count_in_window_empty_history(self):
        """Test transaction count with empty history."""
        engine = VelocityFeatureEngine()
        count = engine._count_in_window(1000, [], 3600)
        assert count == 0
    
    def test_count_in_window_single_transaction(self):
        """Test transaction count with single transaction in window."""
        engine = VelocityFeatureEngine()
        history = [500]
        count = engine._count_in_window(1000, history, 3600)
        assert count == 1
    
    def test_count_in_window_multiple_transactions(self):
        """Test transaction count with multiple transactions."""
        engine = VelocityFeatureEngine()
        history = [100, 500, 800, 900]
        count = engine._count_in_window(1000, history, 1000)
        assert count == 4
    
    def test_count_in_window_outside_window(self):
        """Test that transactions outside window are excluded."""
        engine = VelocityFeatureEngine()
        history = [0, 100, 200]
        count = engine._count_in_window(1000, history, 500)
        assert count == 0
    
    def test_rapid_fire_detection_true(self):
        """Test rapid fire detection when transactions are close."""
        engine = VelocityFeatureEngine(rapid_fire_threshold=300)
        history = [800, 900]
        is_rapid = engine._is_rapid_fire(1000, history)
        assert is_rapid is True
    
    def test_rapid_fire_detection_false(self):
        """Test rapid fire detection when transactions are spread out."""
        engine = VelocityFeatureEngine(rapid_fire_threshold=300)
        history = [100, 400]
        is_rapid = engine._is_rapid_fire(1000, history)
        assert is_rapid is False
    
    def test_rapid_fire_detection_empty_history(self):
        """Test rapid fire detection with no history."""
        engine = VelocityFeatureEngine()
        is_rapid = engine._is_rapid_fire(1000, [])
        assert is_rapid is False
    
    def test_time_since_last_transaction(self):
        """Test calculation of time since last transaction."""
        engine = VelocityFeatureEngine()
        history = [500, 700, 900]
        time_since = engine._time_since_last(1000, history)
        assert time_since == 100
    
    def test_time_since_last_transaction_no_history(self):
        """Test time since last with no history."""
        engine = VelocityFeatureEngine()
        time_since = engine._time_since_last(1000, [])
        assert pd.isna(time_since)
    
    def test_velocity_ratio_calculation(self):
        """Test velocity ratio calculation."""
        engine = VelocityFeatureEngine()
        short_count = 5
        long_count = 10
        ratio = engine._calculate_velocity_ratio(short_count, long_count)
        assert ratio == 0.5
    
    def test_velocity_ratio_zero_long_window(self):
        """Test velocity ratio when long window has no transactions."""
        engine = VelocityFeatureEngine()
        ratio = engine._calculate_velocity_ratio(5, 0)
        assert ratio == 0.0
    
    def test_transform_basic(self, velocity_test_data):
        """Test basic transform on sample data."""
        engine = VelocityFeatureEngine(windows=[3600, 7200])
        result = engine.transform(velocity_test_data)
        
        # Check new columns exist
        assert 'count_1H' in result.columns
        assert 'count_2H' in result.columns
        assert 'velocity_ratio' in result.columns
        assert 'is_rapid_fire' in result.columns
        assert 'time_since_last_txn' in result.columns
    
    def test_transform_preserves_original_columns(self, velocity_test_data):
        """Test that transform preserves original columns."""
        engine = VelocityFeatureEngine()
        result = engine.transform(velocity_test_data)
        
        for col in velocity_test_data.columns:
            assert col in result.columns
    
    def test_transform_correct_counts(self):
        """Test that transaction counts are calculated correctly."""
        df = pd.DataFrame({
            'Time': [0, 1800, 3600, 5400, 7200],
            'Amount': [100, 200, 150, 180, 220]
        })
        
        engine = VelocityFeatureEngine(windows=[3600])
        result = engine.transform(df)
        
        # At Time=5400, should count 3 txns in last 3600s (1800, 3600, 5400)
        assert result.loc[3, 'count_1H'] == 3
    
    def test_transform_acceleration_flag(self):
        """Test transaction acceleration detection."""
        # Accelerating pattern: increasing frequency
        df = pd.DataFrame({
            'Time': [0, 3600, 5400, 6300, 6900],  # Getting closer together
            'Amount': [100] * 5
        })
        
        engine = VelocityFeatureEngine(windows=[3600, 7200])
        result = engine.transform(df)
        
        # Last transaction should show acceleration
        assert result.loc[4, 'is_accelerating'] == True
    
    def test_fit_transform_equivalence(self, velocity_test_data):
        """Test that fit_transform produces same result as transform."""
        engine1 = VelocityFeatureEngine()
        engine2 = VelocityFeatureEngine()
        
        result1 = engine1.fit_transform(velocity_test_data)
        result2 = engine2.transform(velocity_test_data)
        
        pd.testing.assert_frame_equal(result1, result2)
    
    def test_empty_dataframe(self):
        """Test handling of empty dataframe."""
        engine = VelocityFeatureEngine()
        df = pd.DataFrame(columns=['Time', 'Amount'])
        result = engine.transform(df)
        
        assert len(result) == 0
        assert 'count_1H' in result.columns
    
    @pytest.mark.parametrize("window,expected_col", [
        (3600, 'count_1H'),
        (21600, 'count_6H'),
        (86400, 'count_24H'),
    ])
    def test_window_column_naming(self, window, expected_col):
        """Test that window sizes map to correct column names."""
        engine = VelocityFeatureEngine(windows=[window])
        df = pd.DataFrame({'Time': [0, 1000], 'Amount': [100, 200]})
        result = engine.transform(df)
        
        assert expected_col in result.columns
