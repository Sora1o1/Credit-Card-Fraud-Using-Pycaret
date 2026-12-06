"""
Velocity Feature Engineering for Fraud Detection

Velocity features capture the speed and frequency of transactions, which are
critical indicators of fraudulent activity. Fraudsters often make multiple
rapid transactions before the card is blocked.

Business Impact:
- Detects card testing attacks (multiple small transactions)
- Identifies compromised accounts (sudden spike in activity)
- Catches automated fraud bots (inhuman transaction speeds)
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import timedelta


class VelocityFeatureEngine:
    """
    Generate velocity-based features for fraud detection.
    
    These features answer questions like:
    - How many transactions in the last hour?
    - What's the average time between transactions?
    - Is this transaction frequency unusual for this user?
    """
    
    def __init__(self, windows: Optional[List[str]] = None, rapid_fire_threshold: int = 300):
        """
        Initialize the velocity feature engine.
        
        Args:
            windows: Time windows for velocity calculation.
                    Default: ['1H', '6H', '24H', '7D']
            rapid_fire_threshold: Seconds threshold for rapid-fire flag.
        """
        self.windows = windows or ['1H', '6H', '24H', '7D']
        self.rapid_fire_threshold = rapid_fire_threshold
        self.feature_names: List[str] = []
        self.user_col = 'user_id'
        self.time_col = 'timestamp'
        self.baseline_stats: Dict[str, float] = {}

    def _register_features(self, names: List[str]) -> None:
        """Register generated feature names without duplicates."""
        for name in names:
            if name not in self.feature_names:
                self.feature_names.append(name)

    @staticmethod
    def _to_datetime_series(series: pd.Series) -> pd.Series:
        """Convert datetime, string, or numeric seconds into pandas datetime."""
        if pd.api.types.is_datetime64_any_dtype(series):
            return series
        if pd.api.types.is_numeric_dtype(series):
            return pd.to_datetime(series, unit='s', origin='2013-09-01')
        return pd.to_datetime(series)
        
    def fit(self, df: pd.DataFrame, user_col: str = 'user_id', 
            time_col: str = 'timestamp') -> 'VelocityFeatureEngine':
        """
        Fit the feature engine (compute baseline statistics).
        
        Args:
            df: Transaction dataframe
            user_col: Column name for user identifier
            time_col: Column name for timestamp
            
        Returns:
            self
        """
        self.user_col = user_col
        self.time_col = time_col if time_col in df.columns else ('Time' if 'Time' in df.columns else time_col)
        
        # Store baseline statistics for comparison
        if not df.empty:
            self._compute_baseline_stats(df)
        
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate velocity features for the dataframe.
        
        Args:
            df: Transaction dataframe with user_id and timestamp
            
        Returns:
            DataFrame with added velocity features
        """
        df = df.copy()
        self.feature_names = []

        if df.empty:
            return df

        if self.time_col not in df.columns and self.time_col == 'timestamp' and 'Time' in df.columns:
            self.time_col = 'Time'

        temp_user_col_added = False
        if self.user_col not in df.columns:
            df[self.user_col] = 'global_user'
            temp_user_col_added = True
        
        # Ensure timestamp is datetime
        df[self.time_col] = self._to_datetime_series(df[self.time_col])
        
        # Sort by user and time
        df = df.sort_values([self.user_col, self.time_col])
        
        # Generate velocity features for each time window
        for window in self.windows:
            df = self._add_window_features(df, window)
        
        # Add cross-window features
        df = self._add_cross_window_features(df)
        
        # Add time-since-last-transaction
        df = self._add_time_since_last(df)

        if temp_user_col_added:
            df = df.drop(columns=[self.user_col])
        
        return df
    
    def fit_transform(self, df: pd.DataFrame, user_col: str = 'user_id',
                     time_col: str = 'timestamp') -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            df: Transaction dataframe
            user_col: Column name for user identifier
            time_col: Column name for timestamp
            
        Returns:
            DataFrame with velocity features
        """
        return self.fit(df, user_col, time_col).transform(df)
    
    def _compute_baseline_stats(self, df: pd.DataFrame) -> None:
        """Compute baseline statistics for each user."""
        self.baseline_stats = {}
        group_col = self.user_col if self.user_col in df.columns else None
        
        for window in self.windows:
            if group_col:
                counts = df.groupby(group_col).size()
                self.baseline_stats[f'avg_count_{window}'] = float(counts.mean())
            else:
                self.baseline_stats[f'avg_count_{window}'] = float(len(df))
    
    def _add_window_features(self, df: pd.DataFrame, window: str) -> pd.DataFrame:
        """
        Add velocity features for a specific time window.
        
        Features added:
        - count_{window}: Number of transactions in window
        - velocity_{window}: Transactions per hour
        - is_velocity_spike_{window}: Bool indicating unusual activity
        """
        window_key = window
        
        # Rolling count of prior transactions in window per user
        counts = pd.Series(0.0, index=df.index)
        for _, group in df.groupby(self.user_col, sort=False):
            ts_series = pd.Series(1, index=group[self.time_col])
            rolling_counts = ts_series.rolling(window).count() - 1
            counts.loc[group.index] = rolling_counts.values

        df[f'count_{window_key}'] = counts.clip(lower=0)
        
        # Convert window to hours for velocity calculation
        window_hours = pd.Timedelta(window).total_seconds() / 3600
        df[f'velocity_{window_key}'] = df[f'count_{window_key}'] / window_hours if window_hours > 0 else 0.0
        
        # Detect velocity spikes (3x baseline)
        baseline_avg = self.baseline_stats.get(f'avg_count_{window}', 1)
        df[f'is_velocity_spike_{window_key}'] = (
            df[f'count_{window_key}'] > (3 * baseline_avg)
        ).astype(int)
        
        # Add to feature names
        self._register_features([
            f'count_{window_key}',
            f'velocity_{window_key}',
            f'is_velocity_spike_{window_key}'
        ])
        
        return df
    
    def _add_cross_window_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add features that compare velocity across different windows.
        
        These catch patterns like:
        - Sudden burst after period of inactivity
        - Acceleration in transaction frequency
        """
        if len(self.windows) < 2:
            return df
        
        # Short window (most recent)
        short_window = self.windows[0]
        
        # Long window (baseline behavior)
        long_window = self.windows[-1]
        
        # Velocity ratio: short-term vs long-term
        short_vel = df[f'velocity_{short_window}']
        long_vel = df[f'velocity_{long_window}']
        
        # Avoid division by zero
        df['velocity_ratio'] = np.where(
            long_vel > 0,
            short_vel / long_vel,
            0
        )
        
        # Flag acceleration (short-term >> long-term)
        df['is_accelerating'] = (df['velocity_ratio'] > 2.0).astype(int)
        
        # Count difference between windows
        df['count_delta'] = (
            df[f'count_{short_window}'] - df[f'count_{long_window}']
        )
        
        self._register_features([
            'velocity_ratio', 
            'is_accelerating', 
            'count_delta'
        ])
        
        return df
    
    def _add_time_since_last(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add time since last transaction for each user.
        
        Business logic:
        - Very short intervals (<5 min) may indicate automated fraud
        - Very long intervals after burst may indicate account takeover
        """
        # Time since previous transaction (in seconds)
        df['time_since_last_txn'] = (
            df.groupby(self.user_col)[self.time_col]
            .diff()
            .dt.total_seconds()
        )
        
        # Fill first transaction for each user with median (or 0 if single transaction)
        median_time = df['time_since_last_txn'].median()
        fill_value = 0.0 if pd.isna(median_time) else float(median_time)
        df['time_since_last_txn'] = df['time_since_last_txn'].fillna(fill_value)
        
        # Flag suspiciously fast transactions
        df['is_rapid_fire'] = (df['time_since_last_txn'] < self.rapid_fire_threshold).astype(int)
        
        # Inverse: time per transaction (velocity indicator)
        df['seconds_per_txn'] = df['time_since_last_txn']
        
        self._register_features([
            'time_since_last_txn',
            'is_rapid_fire',
            'seconds_per_txn'
        ])
        
        return df
    
    def get_feature_names(self) -> List[str]:
        """Return list of generated feature names."""
        return self.feature_names
    
    def get_feature_importance_description(self) -> Dict[str, str]:
        """
        Return business descriptions for each feature.
        
        Useful for documentation and explaining model decisions.
        """
        return {
            'count_1H': 'Number of transactions in last 1 hour (card testing detection)',
            'velocity_1H': 'Transaction rate per hour (automated fraud detection)',
            'is_velocity_spike_1H': 'Unusual burst of activity (compromised account flag)',
            'count_24H': 'Daily transaction volume (behavioral baseline)',
            'velocity_ratio': 'Short-term vs long-term activity ratio (acceleration detection)',
            'is_accelerating': 'Increasing transaction frequency (takeover indicator)',
            'time_since_last_txn': 'Seconds since previous transaction (timing analysis)',
            'is_rapid_fire': 'Rapid-fire transactions <5min apart (bot detection)',
            'count_delta': 'Change in transaction volume (pattern shift detection)'
        }


# Example usage and testing
if __name__ == "__main__":
    # Create sample data
    np.random.seed(42)
    
    sample_data = pd.DataFrame({
        'user_id': np.random.choice(['user_1', 'user_2', 'user_3'], 100),
        'timestamp': pd.date_range('2024-01-01', periods=100, freq='1H'),
        'amount': np.random.uniform(10, 1000, 100)
    })
    
    # Add some fraudulent patterns
    # User_1: Rapid fire transactions
    fraud_indices = sample_data[sample_data['user_id'] == 'user_1'].index[:10]
    sample_data.loc[fraud_indices, 'timestamp'] = pd.date_range(
        '2024-01-01 12:00', periods=10, freq='2min'
    )
    
    # Initialize and apply velocity features
    velocity_engine = VelocityFeatureEngine()
    result = velocity_engine.fit_transform(sample_data)
    
    print("Generated Velocity Features:")
    print(result[['user_id', 'timestamp', 'count_1H', 'velocity_1H', 
                  'is_rapid_fire', 'velocity_ratio']].head(15))
    
    print("\nFeature Descriptions:")
    for feat, desc in velocity_engine.get_feature_importance_description().items():
        print(f"  {feat}: {desc}")
    
    print(f"\nTotal features generated: {len(velocity_engine.get_feature_names())}")
