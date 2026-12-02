"""
Performance tests for latency and throughput.
"""

import pytest
import pandas as pd
import numpy as np
import time
from feature_engineering import (
    VelocityFeatureEngine,
    BehavioralFeatureEngine,
    TemporalFeatureEngine,
    RiskScorer
)


@pytest.mark.performance
class TestLatencyPerformance:
    """Performance tests for latency requirements."""
    
    @pytest.mark.slow
    def test_single_transaction_latency(self):
        """Test that single transaction processes in <100ms."""
        df = pd.DataFrame({
            'Time': [1000],
            'Amount': [150.0],
            'Class': [0]
        })
        
        # Warm up
        _ = VelocityFeatureEngine().transform(df)
        
        # Measure
        iterations = 100
        times = []
        
        for _ in range(iterations):
            start = time.perf_counter()
            
            df_result = df.copy()
            df_result = VelocityFeatureEngine().transform(df_result)
            df_result = BehavioralFeatureEngine().transform(df_result)
            df_result = TemporalFeatureEngine().transform(df_result)
            df_result = RiskScorer().calculate_risk_score(df_result)
            
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms
        
        p50 = np.percentile(times, 50)
        p95 = np.percentile(times, 95)
        p99 = np.percentile(times, 99)
        
        print(f"\nLatency (ms): p50={p50:.2f}, p95={p95:.2f}, p99={p99:.2f}")
        
        # Requirements
        assert p95 < 100, f"P95 latency {p95:.2f}ms exceeds 100ms threshold"
    
    @pytest.mark.slow
    def test_batch_processing_throughput(self):
        """Test throughput for batch processing."""
        batch_size = 1000
        df = pd.DataFrame({
            'Time': np.arange(batch_size),
            'Amount': np.random.lognormal(4, 2, batch_size),
            'Class': np.zeros(batch_size)
        })
        
        # Add V features
        for i in range(1, 29):
            df[f'V{i}'] = np.random.randn(batch_size)
        
        start = time.perf_counter()
        
        df = VelocityFeatureEngine().transform(df)
        df = BehavioralFeatureEngine().transform(df)
        df = TemporalFeatureEngine().transform(df)
        df = RiskScorer().calculate_risk_score(df)
        
        end = time.perf_counter()
        
        duration = end - start
        throughput = batch_size / duration
        
        print(f"\nThroughput: {throughput:.0f} transactions/second")
        
        # Should process > 1000 TPS
        assert throughput > 1000, f"Throughput {throughput:.0f} TPS below 1000 threshold"
    
    def test_velocity_feature_scalability(self):
        """Test velocity features scale linearly."""
        sizes = [100, 500, 1000]
        times = []
        
        for size in sizes:
            df = pd.DataFrame({
                'Time': np.arange(size),
                'Amount': np.random.lognormal(4, 2, size)
            })
            
            start = time.perf_counter()
            _ = VelocityFeatureEngine().transform(df)
            end = time.perf_counter()
            
            times.append(end - start)
        
        # Time should scale roughly linearly
        # Ratio of time for 1000 vs 100 should be < 15x
        ratio = times[2] / times[0]
        assert ratio < 15, f"Scaling ratio {ratio:.1f}x indicates poor scalability"
    
    def test_memory_usage(self):
        """Test memory usage stays reasonable."""
        import tracemalloc
        
        df = pd.DataFrame({
            'Time': np.arange(10000),
            'Amount': np.random.lognormal(4, 2, 10000),
            'Class': np.zeros(10000)
        })
        
        tracemalloc.start()
        
        df = VelocityFeatureEngine().transform(df)
        df = BehavioralFeatureEngine().transform(df)
        df = TemporalFeatureEngine().transform(df)
        df = RiskScorer().calculate_risk_score(df)
        
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        peak_mb = peak / 1024 / 1024
        
        print(f"\nPeak memory usage: {peak_mb:.2f} MB")
        
        # Should use < 100MB for 10k transactions
        assert peak_mb < 100, f"Peak memory {peak_mb:.1f}MB exceeds 100MB threshold"


@pytest.mark.performance
class TestConcurrencyPerformance:
    """Test performance under concurrent load."""
    
    @pytest.mark.slow
    def test_concurrent_requests(self):
        """Test processing multiple requests concurrently."""
        from concurrent.futures import ThreadPoolExecutor
        
        def process_transaction():
            df = pd.DataFrame({
                'Time': [np.random.randint(0, 100000)],
                'Amount': [np.random.lognormal(4, 2)],
                'Class': [0]
            })
            
            df = VelocityFeatureEngine().transform(df)
            df = BehavioralFeatureEngine().transform(df)
            df = TemporalFeatureEngine().transform(df)
            df = RiskScorer().calculate_risk_score(df)
            
            return df
        
        n_requests = 100
        
        start = time.perf_counter()
        
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(process_transaction) for _ in range(n_requests)]
            results = [f.result() for f in futures]
        
        end = time.perf_counter()
        
        duration = end - start
        throughput = n_requests / duration
        
        print(f"\nConcurrent throughput: {throughput:.0f} requests/second")
        
        # All requests should complete successfully
        assert len(results) == n_requests
        
        # Should handle > 50 concurrent requests/second
        assert throughput > 50
