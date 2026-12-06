"""
Behavioral Feature Engineering for Fraud Detection

Behavioral features capture deviations from a user's normal spending patterns.
Fraudsters typically behave differently from the legitimate account holder.

Business Impact:
- Detects account takeover (spending pattern changes)
- Identifies unusual merchant categories
- Catches out-of-pattern transaction amounts
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from scipy import stats


class BehavioralFeatureEngine:
    """
    Generate behavioral analysis features comparing current transaction
    to user's historical patterns.
    
    Key questions answered:
    - Is this amount unusual for this user?
    - Is this merchant category normal?
    - Has spending behavior changed recently?
    """
    
    def __init__(self, lookback_days: int = 30, min_transactions: int = 5):
        """
        Initialize behavioral feature engine.
        
        Args:
            lookback_days: Days of history to use for baseline
            min_transactions: Minimum transactions needed for user profile
        """
        self.lookback_days = lookback_days
        self.min_transactions = min_transactions
        self.user_profiles = {}
        self.feature_names: List[str] = []
        self.user_col = 'user_id'
        self.amount_col = 'amount'
        self.time_col = 'timestamp'
        self.merchant_col: Optional[str] = None

    def _register_features(self, names: List[str]) -> None:
        """Register generated feature names without duplicates."""
        for name in names:
            if name not in self.feature_names:
                self.feature_names.append(name)

    @staticmethod
    def _resolve_columns(df: pd.DataFrame, user_col: str, amount_col: str, time_col: str):
        """Resolve standard or Kaggle-style column names safely."""
        resolved_amount = amount_col if amount_col in df.columns else ('Amount' if 'Amount' in df.columns else amount_col)
        resolved_time = time_col if time_col in df.columns else ('Time' if 'Time' in df.columns else time_col)
        return user_col, resolved_amount, resolved_time

    @staticmethod
    def _to_datetime_series(series: pd.Series) -> pd.Series:
        """Convert datetime, string, or numeric seconds into pandas datetime."""
        if pd.api.types.is_datetime64_any_dtype(series):
            return series
        if pd.api.types.is_numeric_dtype(series):
            return pd.to_datetime(series, unit='s', origin='2013-09-01')
        return pd.to_datetime(series)
        
    def fit(self, df: pd.DataFrame, user_col: str = 'user_id',
            amount_col: str = 'amount', time_col: str = 'timestamp',
            merchant_col: Optional[str] = None) -> 'BehavioralFeatureEngine':
        """
        Build behavioral profiles for each user.
        
        Args:
            df: Historical transaction data
            user_col: User identifier column
            amount_col: Transaction amount column
            time_col: Timestamp column
            merchant_col: Merchant/category column (optional)
            
        Returns:
            self
        """
        self.user_col, self.amount_col, self.time_col = self._resolve_columns(
            df, user_col, amount_col, time_col
        )
        self.merchant_col = merchant_col
        
        # Build user profiles from historical data
        if not df.empty:
            self._build_user_profiles(df)
        
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add behavioral features to transactions.
        
        Args:
            df: Transaction dataframe
            
        Returns:
            DataFrame with behavioral features
        """
        df = df.copy()
        self.feature_names = []

        if df.empty:
            return df

        self.user_col, self.amount_col, self.time_col = self._resolve_columns(
            df, self.user_col, self.amount_col, self.time_col
        )
        temp_user_col_added = False
        if self.user_col not in df.columns:
            df[self.user_col] = 'global_user'
            temp_user_col_added = True
        
        # Amount-based behavioral features
        df = self._add_amount_features(df)
        
        # Time-based behavioral features
        df = self._add_temporal_behavior(df)
        
        # Merchant-based features (if available)
        if self.merchant_col and self.merchant_col in df.columns:
            df = self._add_merchant_features(df)
        
        # Pattern change detection
        df = self._add_pattern_change_features(df)

        if temp_user_col_added:
            df = df.drop(columns=[self.user_col])
        
        return df
    
    def fit_transform(self, df: pd.DataFrame, user_col: str = 'user_id',
                     amount_col: str = 'amount', time_col: str = 'timestamp',
                     merchant_col: Optional[str] = None) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(df, user_col, amount_col, time_col, merchant_col).transform(df)
    
    def _build_user_profiles(self, df: pd.DataFrame) -> None:
        """
        Build statistical profiles for each user based on history.
        
        Profile includes:
        - Amount statistics (mean, std, min, max, percentiles)
        - Temporal patterns (preferred hours, days)
        - Merchant preferences (if available)
        """
        self.user_profiles = {}
        work_df = df.copy()
        if self.user_col not in work_df.columns:
            work_df[self.user_col] = 'global_user'
        work_df[self.time_col] = self._to_datetime_series(work_df[self.time_col])

        for user_id in work_df[self.user_col].unique():
            user_data = work_df[work_df[self.user_col] == user_id]
            
            # Need minimum transactions for reliable profile
            if len(user_data) < self.min_transactions:
                self.user_profiles[user_id] = self._get_default_profile()
                continue
            
            amounts = user_data[self.amount_col]
            times = user_data[self.time_col]
            
            profile = {
                # Amount statistics
                'amount_mean': float(amounts.mean()),
                'amount_std': float(amounts.std()) if len(amounts) > 1 else float(amounts.mean()) * 0.5,
                'amount_median': float(amounts.median()),
                'amount_min': float(amounts.min()),
                'amount_max': float(amounts.max()),
                'amount_p25': float(amounts.quantile(0.25)),
                'amount_p75': float(amounts.quantile(0.75)),
                'amount_p90': float(amounts.quantile(0.90)),
                
                # Temporal patterns
                'avg_hour': float(times.dt.hour.mean()),
                'typical_day': int(times.dt.dayofweek.mode()[0]) if len(user_data) > 0 else 3,
                
                # Transaction frequency
                'avg_daily_txns': len(user_data) / max(1, (times.max() - times.min()).days),
                
                # Total transactions
                'total_txns': len(user_data)
            }
            
            # Merchant patterns (if available)
            if self.merchant_col and self.merchant_col in user_data.columns:
                merchant_counts = user_data[self.merchant_col].value_counts()
                profile['top_merchants'] = set(merchant_counts.head(5).index)
                profile['merchant_diversity'] = len(merchant_counts)
            
            self.user_profiles[user_id] = profile
    
    def _get_default_profile(self) -> Dict:
        """Return default profile for new users."""
        return {
            'amount_mean': 100,
            'amount_std': 50,
            'amount_median': 80,
            'amount_min': 10,
            'amount_max': 500,
            'amount_p25': 50,
            'amount_p75': 150,
            'amount_p90': 200,
            'avg_hour': 14,
            'typical_day': 3,
            'avg_daily_txns': 2,
            'total_txns': 0,
            'top_merchants': set(),
            'merchant_diversity': 0
        }
    
    def _add_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add features comparing transaction amount to user's normal behavior.
        
        Features:
        - Z-score of amount (standard deviations from mean)
        - Deviation percentage from median
        - Is amount in typical range (p25-p75)?
        - Is amount an outlier (>p90)?
        """
        def compute_amount_features(row):
            user_id = row[self.user_col]
            amount = row[self.amount_col]
            
            profile = self.user_profiles.get(user_id, self._get_default_profile())
            
            # Z-score (standardized deviation)
            z_score = (amount - profile['amount_mean']) / max(profile['amount_std'], 1)
            
            # Percentage deviation from median
            pct_deviation = ((amount - profile['amount_median']) / 
                           max(profile['amount_median'], 1)) * 100
            
            # Is in typical range (IQR)
            in_typical_range = int(profile['amount_p25'] <= amount <= profile['amount_p75'])
            
            # Is outlier (above 90th percentile)
            is_outlier = int(amount > profile['amount_p90'])
            
            # Exceeds historical maximum
            exceeds_max = int(amount > profile['amount_max'])
            
            # Ratio to user's average
            amount_ratio = amount / max(profile['amount_mean'], 1)
            
            return pd.Series({
                'amount_z_score': z_score,
                'amount_pct_deviation': pct_deviation,
                'in_typical_amount_range': in_typical_range,
                'is_amount_outlier': is_outlier,
                'exceeds_historical_max': exceeds_max,
                'amount_to_avg_ratio': amount_ratio
            })
        
        amount_features = df.apply(compute_amount_features, axis=1)
        df = pd.concat([df, amount_features], axis=1)
        
        self._register_features(amount_features.columns.tolist())
        
        return df
    
    def _add_temporal_behavior(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add features for temporal behavior patterns.
        
        Features:
        - Deviation from typical transaction hour
        - Is usual day of week?
        - Night transaction flag (unusual hours)
        """
        times = self._to_datetime_series(df[self.time_col])

        def compute_temporal_features(row, txn_time):
            user_id = row[self.user_col]
            
            profile = self.user_profiles.get(user_id, self._get_default_profile())
            
            # Hour deviation
            hour_diff = abs(txn_time.hour - profile['avg_hour'])
            # Circular distance (accounting for 24-hour wrap)
            hour_diff = min(hour_diff, 24 - hour_diff)
            
            # Day of week match
            is_typical_day = int(txn_time.dayofweek == profile['typical_day'])
            
            # Night transaction (11PM - 5AM)
            is_night_txn = int(txn_time.hour >= 23 or txn_time.hour <= 5)
            
            # Weekend transaction
            is_weekend = int(txn_time.dayofweek >= 5)
            
            return pd.Series({
                'hour_deviation': hour_diff,
                'is_typical_day': is_typical_day,
                'is_night_transaction': is_night_txn,
                'is_weekend': is_weekend
            })
        
        temporal_features = pd.DataFrame(
            [compute_temporal_features(row, t) for (_, row), t in zip(df.iterrows(), times)],
            index=df.index
        )
        df = pd.concat([df, temporal_features], axis=1)
        
        self._register_features(temporal_features.columns.tolist())
        
        return df
    
    def _add_merchant_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add merchant behavior features (if merchant data available).
        
        Features:
        - Is familiar merchant?
        - Merchant category deviation
        """
        def compute_merchant_features(row):
            user_id = row[self.user_col]
            merchant = row[self.merchant_col]
            
            profile = self.user_profiles.get(user_id, self._get_default_profile())
            
            # Is this a familiar merchant?
            is_familiar = int(merchant in profile['top_merchants'])
            
            # New merchant flag (potential risk when user has an established profile)
            is_new_merchant = int(not is_familiar and profile['total_txns'] >= self.min_transactions)
            
            return pd.Series({
                'is_familiar_merchant': is_familiar,
                'is_new_merchant': is_new_merchant
            })
        
        merchant_features = df.apply(compute_merchant_features, axis=1)
        df = pd.concat([df, merchant_features], axis=1)
        
        self._register_features(merchant_features.columns.tolist())
        
        return df
    
    def _add_pattern_change_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect sudden changes in behavior patterns.
        
        Features:
        - Multiple deviations (unusual on multiple dimensions)
        - Composite risk score
        """
        # Count number of unusual patterns
        unusual_flags = [
            'is_amount_outlier',
            'exceeds_historical_max',
            'is_night_transaction'
        ]
        
        # Add merchant flags if available
        if 'is_new_merchant' in df.columns:
            unusual_flags.append('is_new_merchant')
        
        # Count how many unusual patterns are present
        df['unusual_pattern_count'] = df[unusual_flags].sum(axis=1)
        
        # Multiple unusual patterns = higher risk
        df['multiple_unusual_patterns'] = (df['unusual_pattern_count'] >= 2).astype(int)
        
        # Composite behavioral risk score (0-100)
        df['behavioral_risk_score'] = (
            (abs(df['amount_z_score']) * 10) +  # Z-score weight
            (df['unusual_pattern_count'] * 20) +  # Pattern count weight
            (df['is_amount_outlier'] * 15) +  # Outlier weight
            (df['exceeds_historical_max'] * 25) +  # Exceeds max weight
            (df['is_night_transaction'] * 10)  # Night weight
        ).clip(0, 100)
        
        self._register_features([
            'unusual_pattern_count',
            'multiple_unusual_patterns',
            'behavioral_risk_score'
        ])
        
        return df
    
    def get_feature_names(self) -> List[str]:
        """Return list of generated feature names."""
        return self.feature_names
    
    def get_user_profile(self, user_id: str) -> Dict:
        """Get behavioral profile for a specific user."""
        return self.user_profiles.get(user_id, self._get_default_profile())
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """Return business descriptions for features."""
        return {
            'amount_z_score': 'Standard deviations from user average (outlier detection)',
            'amount_pct_deviation': 'Percentage deviation from typical spending',
            'in_typical_amount_range': 'Within normal spending range (IQR)',
            'is_amount_outlier': 'Unusually large transaction for this user',
            'exceeds_historical_max': 'Exceeds largest previous transaction',
            'amount_to_avg_ratio': 'Ratio to user average spend',
            'hour_deviation': 'Hours away from typical transaction time',
            'is_night_transaction': 'Transaction during unusual hours (11PM-5AM)',
            'behavioral_risk_score': 'Composite risk score (0-100) based on deviations',
            'unusual_pattern_count': 'Number of unusual behavioral flags',
            'multiple_unusual_patterns': 'Multiple deviations detected (high risk)'
        }


# Example usage
if __name__ == "__main__":
    # Create sample historical data
    np.random.seed(42)
    
    # Normal user behavior
    historical_data = pd.DataFrame({
        'user_id': ['user_1'] * 50 + ['user_2'] * 50,
        'amount': np.concatenate([
            np.random.normal(100, 30, 50),  # User 1: avg $100
            np.random.normal(500, 100, 50)  # User 2: avg $500
        ]),
        'timestamp': pd.date_range('2024-01-01', periods=100, freq='6H'),
    })
    
    # Test transactions (some fraudulent)
    test_data = pd.DataFrame({
        'user_id': ['user_1', 'user_1', 'user_2'],
        'amount': [95, 850, 2000],  # Normal, Unusual, Very unusual
        'timestamp': pd.to_datetime(['2024-02-01 14:00', '2024-02-01 02:00', '2024-02-01 10:00'])
    })
    
    # Train and apply behavioral features
    behavioral_engine = BehavioralFeatureEngine()
    behavioral_engine.fit(historical_data)
    result = behavioral_engine.transform(test_data)
    
    print("Behavioral Analysis Results:")
    print(result[['user_id', 'amount', 'amount_z_score', 'is_amount_outlier',
                  'behavioral_risk_score', 'unusual_pattern_count']])
    
    print("\nUser Profiles:")
    for user in ['user_1', 'user_2']:
        profile = behavioral_engine.get_user_profile(user)
        print(f"\n{user}:")
        print(f"  Average amount: ${profile['amount_mean']:.2f}")
        print(f"  Typical range: ${profile['amount_p25']:.2f} - ${profile['amount_p75']:.2f}")
        print(f"  Max seen: ${profile['amount_max']:.2f}")
