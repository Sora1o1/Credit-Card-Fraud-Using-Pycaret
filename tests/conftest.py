"""
Pytest configuration and shared fixtures for fraud detection tests.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture
def sample_transaction():
    """Single transaction for testing."""
    return {
        'Time': 100,
        'V1': -1.5, 'V2': 2.3, 'V3': -0.8, 'V4': 1.2, 'V5': -0.5,
        'V6': 0.3, 'V7': -1.1, 'V8': 0.7, 'V9': -0.9, 'V10': 1.5,
        'V11': -0.4, 'V12': 1.8, 'V13': -1.2, 'V14': 0.6, 'V15': -0.7,
        'V16': 0.9, 'V17': -1.3, 'V18': 1.1, 'V19': -0.6, 'V20': 0.8,
        'V21': -1.0, 'V22': 1.4, 'V23': -0.3, 'V24': 0.5, 'V25': -0.2,
        'V26': 0.4, 'V27': -0.1, 'V28': 0.2,
        'Amount': 149.62
    }


@pytest.fixture
def sample_dataframe():
    """Sample dataframe with multiple transactions."""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'Time': np.arange(n_samples),
        'Amount': np.random.lognormal(4, 2, n_samples),
        'Class': np.random.choice([0, 1], n_samples, p=[0.998, 0.002])
    }
    
    # Add V1-V28 features
    for i in range(1, 29):
        data[f'V{i}'] = np.random.randn(n_samples)
    
    return pd.DataFrame(data)


@pytest.fixture
def fraud_transaction():
    """Known fraudulent transaction for testing."""
    return {
        'Time': 50000,
        'V1': 2.5, 'V2': -3.2, 'V3': 1.8, 'V4': -2.1, 'V5': 2.7,
        'V6': -1.9, 'V7': 2.3, 'V8': -1.5, 'V9': 2.1, 'V10': -2.8,
        'V11': 1.7, 'V12': -2.4, 'V13': 2.0, 'V14': -1.8, 'V15': 2.2,
        'V16': -2.0, 'V17': 1.9, 'V18': -2.3, 'V19': 2.4, 'V20': -1.7,
        'V21': 2.6, 'V22': -2.2, 'V23': 1.6, 'V24': -1.4, 'V25': 2.9,
        'V26': -2.5, 'V27': 1.3, 'V28': -1.6,
        'Amount': 2500.00
    }


@pytest.fixture
def legitimate_transaction():
    """Known legitimate transaction for testing."""
    return {
        'Time': 25000,
        'V1': 0.1, 'V2': -0.2, 'V3': 0.15, 'V4': -0.1, 'V5': 0.05,
        'V6': -0.08, 'V7': 0.12, 'V8': -0.15, 'V9': 0.09, 'V10': -0.11,
        'V11': 0.07, 'V12': -0.13, 'V13': 0.14, 'V14': -0.06, 'V15': 0.08,
        'V16': -0.09, 'V17': 0.11, 'V18': -0.14, 'V19': 0.13, 'V20': -0.07,
        'V21': 0.06, 'V22': -0.12, 'V23': 0.10, 'V24': -0.05, 'V25': 0.04,
        'V26': -0.11, 'V27': 0.09, 'V28': -0.08,
        'Amount': 45.50
    }


@pytest.fixture
def velocity_test_data():
    """Test data for velocity features."""
    timestamps = [0, 300, 600, 900, 1200, 1500, 3600, 7200]  # seconds
    amounts = [50, 100, 75, 200, 150, 80, 60, 120]
    
    return pd.DataFrame({
        'Time': timestamps,
        'Amount': amounts,
        'Class': [0] * len(timestamps)
    })


@pytest.fixture
def mock_model():
    """Mock ML model for testing."""
    class MockModel:
        def predict(self, X):
            """Return 0 for all predictions."""
            return np.zeros(len(X))
        
        def predict_proba(self, X):
            """Return low fraud probability for all."""
            n = len(X)
            return np.column_stack([
                np.full(n, 0.95),  # Legitimate probability
                np.full(n, 0.05)   # Fraud probability
            ])
    
    return MockModel()


@pytest.fixture
def test_config():
    """Test configuration dictionary."""
    return {
        'model_path': 'tests/fixtures/mock_model.pkl',
        'threshold': 0.7,
        'velocity_windows': [3600, 21600, 86400],  # 1H, 6H, 24H
        'behavioral_lookback': 30,  # days
        'risk_weights': {
            'velocity': 0.4,
            'behavioral': 0.3,
            'temporal': 0.3
        }
    }


@pytest.fixture(scope="session")
def temp_dir(tmp_path_factory):
    """Temporary directory for test files."""
    return tmp_path_factory.mktemp("test_data")


# Pytest markers
def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "unit: Unit tests for individual components"
    )
    config.addinivalue_line(
        "markers", "integration: Integration tests for workflows"
    )
    config.addinivalue_line(
        "markers", "performance: Performance and load tests"
    )
    config.addinivalue_line(
        "markers", "slow: Tests that take >1 second"
    )
