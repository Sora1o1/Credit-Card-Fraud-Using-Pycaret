"""
Temporal Feature Engineering for Fraud Detection

Time-based patterns are crucial for fraud detection. Legitimate and fraudulent
transactions have different temporal signatures.

Business Impact:
- Detects after-hours fraud attempts
- Identifies weekend/holiday attack patterns
- Catches timezone anomalies
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime


class TemporalFeatureEngine:
    """
    Extract sophisticated time-based features from transactions.
    
    Key insights:
    - Fraudsters often operate outside business hours
    - Weekend/holiday patterns differ from weekday
    - Time since account opening matters
    """
    
    def __init__(self):
        """Initialize temporal feature engine."""
        self.feature_names: List[str] = []

    def _register_features(self, names: List[str]) -> None:
        """Register generated feature names without duplicates."""
        for name in names:
            if name not in self.feature_names:
                self.feature_names.append(name)

    def _to_datetime_series(self, series: pd.Series) -> pd.Series:
        """Convert datetime, string, or numeric seconds into pandas datetime."""
        if pd.api.types.is_datetime64_any_dtype(series):
            return series
        if pd.api.types.is_numeric_dtype(series):
            return pd.to_datetime(series, unit='s', origin='2013-09-01')
        return pd.to_datetime(series)
        
    def transform(self, df: pd.DataFrame, time_col: str = 'timestamp',
                 account_creation_col: Optional[str] = None) -> pd.DataFrame:
        """
        Generate temporal features.
        
        Args:
            df: Transaction dataframe
            time_col: Timestamp column name
            account_creation_col: Account creation date (if available)
            
        Returns:
            DataFrame with temporal features
        """
        df = df.copy()
        self.feature_names = []

        if time_col not in df.columns and time_col == 'timestamp' and 'Time' in df.columns:
            time_col = 'Time'

        if time_col not in df.columns:
            raise KeyError(f"Timestamp column '{time_col}' not found in dataframe")

        df[time_col] = self._to_datetime_series(df[time_col])

        if df.empty:
            return df
        
        # Extract basic time components
        df = self._add_time_components(df, time_col)
        
        # Add derived temporal features
        df = self._add_risk_periods(df)
        
        # Add cyclical features (for ML models)
        df = self._add_cyclical_features(df)
        
        # Account age features (if available)
        if account_creation_col and account_creation_col in df.columns:
            df = self._add_account_age_features(df, time_col, account_creation_col)
        
        return df
    
    def _add_time_components(self, df: pd.DataFrame, time_col: str) -> pd.DataFrame:
        """Extract basic time components."""
        df['hour'] = df[time_col].dt.hour
        df['day_of_week'] = df[time_col].dt.dayofweek  # 0=Monday, 6=Sunday
        df['day_of_month'] = df[time_col].dt.day
        df['month'] = df[time_col].dt.month
        df['quarter'] = df[time_col].dt.quarter
        df['year'] = df[time_col].dt.year
        
        self._register_features([
            'hour', 'day_of_week', 'day_of_month', 'month', 'quarter', 'year'
        ])
        
        return df
    
    def _add_risk_periods(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add features for high-risk time periods.
        
        Risk periods for fraud:
        - Late night (11PM - 6AM)
        - Weekends
        - Holidays
        - First/last day of month (payday targeting)
        """
        # Night transactions (11PM - 6AM)
        df['is_night'] = ((df['hour'] >= 23) | (df['hour'] <= 6)).astype(int)
        
        # Business hours (9AM - 5PM weekdays)
        df['is_business_hours'] = (
            (df['hour'] >= 9) & (df['hour'] <= 17) & (df['day_of_week'] < 5)
        ).astype(int)
        
        # Weekend
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Peak fraud hours (2-4 AM)
        df['is_peak_fraud_hour'] = (
            (df['hour'] >= 2) & (df['hour'] <= 4)
        ).astype(int)
        
        # Payday periods (first 3 and last 3 days of month)
        df['is_payday_period'] = (
            (df['day_of_month'] <= 3) | (df['day_of_month'] >= 28)
        ).astype(int)
        
        # Holiday season (November-December)
        df['is_holiday_season'] = (df['month'].isin([11, 12])).astype(int)
        
        self._register_features([
            'is_night', 'is_business_hours', 'is_weekend',
            'is_peak_fraud_hour', 'is_payday_period', 'is_holiday_season'
        ])
        
        return df
    
    def _add_cyclical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add cyclical encoding for time features.
        
        Why: Hour 23 and hour 0 are close in time, but numerically far apart.
        Solution: Encode as sine/cosine to preserve cyclical nature.
        """
        # Hour cyclical encoding (24-hour cycle)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # Day of week cyclical (7-day cycle)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Month cyclical (12-month cycle)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        self._register_features([
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos'
        ])
        
        return df
    
    def _add_account_age_features(self, df: pd.DataFrame, time_col: str,
                                  account_creation_col: str) -> pd.DataFrame:
        """
        Add features based on account age.
        
        New accounts have higher fraud risk (account testing).
        """
        # Ensure datetime
        if not pd.api.types.is_datetime64_any_dtype(df[account_creation_col]):
            df[account_creation_col] = pd.to_datetime(df[account_creation_col])
        
        # Account age in days
        df['account_age_days'] = (
            df[time_col] - df[account_creation_col]
        ).dt.total_seconds() / 86400
        
        # New account flag (<30 days)
        df['is_new_account'] = (df['account_age_days'] < 30).astype(int)
        
        # Very new account (<7 days) - higher risk
        df['is_very_new_account'] = (df['account_age_days'] < 7).astype(int)
        
        # Account age buckets
        df['account_age_bucket'] = pd.cut(
            df['account_age_days'],
            bins=[-1, 7, 30, 90, 365, float('inf')],
            labels=['<1week', '1week-1month', '1-3months', '3-12months', '>1year']
        )
        
        self._register_features([
            'account_age_days', 'is_new_account', 'is_very_new_account'
        ])
        
        return df
    
    def get_feature_names(self) -> List[str]:
        """Return list of generated feature names."""
        return self.feature_names
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """Return business descriptions for features."""
        return {
            'hour': 'Hour of day (0-23)',
            'day_of_week': 'Day of week (0=Mon, 6=Sun)',
            'is_night': 'Transaction during night hours (11PM-6AM) - high fraud risk',
            'is_business_hours': 'During business hours (9AM-5PM weekdays)',
            'is_weekend': 'Weekend transaction',
            'is_peak_fraud_hour': 'Peak fraud hours (2-4 AM)',
            'is_payday_period': 'Near payday (first/last 3 days of month)',
            'hour_sin/cos': 'Cyclical hour encoding for ML models',
            'day_sin/cos': 'Cyclical day-of-week encoding',
            'account_age_days': 'Days since account creation',
            'is_new_account': 'Account less than 30 days old - higher risk',
            'is_very_new_account': 'Account less than 7 days old - very high risk'
        }


# Example usage
if __name__ == "__main__":
    # Create sample data with various time patterns
    sample_data = pd.DataFrame({
        'timestamp': pd.to_datetime([
            '2024-01-15 14:30:00',  # Afternoon, weekday
            '2024-01-15 02:30:00',  # Peak fraud hour
            '2024-01-20 22:00:00',  # Weekend night
            '2024-01-01 10:00:00',  # Payday period
            '2024-12-25 03:00:00',  # Holiday, night
        ]),
        'account_creation': pd.to_datetime([
            '2023-01-01',  # Old account
            '2024-01-10',  # New account
            '2023-06-15',  # Mid-age
            '2024-01-01',  # Very new
            '2022-01-01',  # Very old
        ])
    })
    
    # Apply temporal features
    temporal_engine = TemporalFeatureEngine()
    result = temporal_engine.transform(sample_data, account_creation_col='account_creation')
    
    print("Temporal Features Generated:")
    print(result[['timestamp', 'hour', 'is_night', 'is_peak_fraud_hour',
                  'is_weekend', 'account_age_days', 'is_new_account']])
    
    print("\nRisk Assessment:")
    for idx, row in result.iterrows():
        risk_factors = []
        if row['is_night']:
            risk_factors.append("Night transaction")
        if row['is_peak_fraud_hour']:
            risk_factors.append("Peak fraud hour")
        if row['is_new_account']:
            risk_factors.append("New account")
        if row['is_weekend']:
            risk_factors.append("Weekend")
        
        print(f"Transaction {idx+1}: {', '.join(risk_factors) if risk_factors else 'Low temporal risk'}")
