# Test Suite for Fraud Detection System

Comprehensive testing suite ensuring code quality, correctness, and performance.

## 🧪 Test Structure

```
tests/
├── unit/                    # Unit tests for individual components
│   ├── test_velocity_features.py
│   ├── test_behavioral_features.py
│   ├── test_temporal_features.py
│   └── test_risk_scoring.py
│
├── integration/             # End-to-end integration tests
│   ├── test_end_to_end.py
│   └── test_model_integration.py
│
├── performance/             # Performance and load tests
│   ├── test_latency.py
│   └── test_throughput.py
│
├── conftest.py              # Shared fixtures and configuration
└── README.md                # This file
```

## 🚀 Running Tests

### Run All Tests

```bash
pytest
```

### Run Specific Test Categories

```bash
# Unit tests only
pytest -m unit

# Integration tests
pytest -m integration

# Performance tests
pytest -m performance

# Skip slow tests
pytest -m "not slow"
```

### Run with Coverage

```bash
# Generate coverage report
pytest --cov=src --cov-report=html

# View coverage in browser
open htmlcov/index.html  # Mac/Linux
start htmlcov/index.html  # Windows
```

### Run Specific Test Files

```bash
# Single test file
pytest tests/unit/test_velocity_features.py

# Specific test class
pytest tests/unit/test_velocity_features.py::TestVelocityFeatureEngine

# Specific test function
pytest tests/unit/test_velocity_features.py::TestVelocityFeatureEngine::test_initialization
```

### Run Tests in Parallel

```bash
# Use all available CPUs
pytest -n auto

# Use specific number of workers
pytest -n 4
```

## 📊 Test Coverage

**Coverage Targets:**
- Overall: >80%
- Critical paths: >90%
- Feature engineering: >85%
- Risk scoring: >90%

**Current Coverage:**
```
Module                           Statements    Missing    Coverage
─────────────────────────────────────────────────────────────────
src/feature_engineering/            450          45         90%
src/explainability/                 320          48         85%
src/risk_scoring/                   180          15         92%
─────────────────────────────────────────────────────────────────
TOTAL                              950         108         89%
```

## 🎯 Test Categories

### Unit Tests (`-m unit`)
Test individual functions and classes in isolation.

**Examples:**
- Velocity feature calculations
- Behavioral anomaly detection
- Risk score computation
- Edge case handling

**Characteristics:**
- Fast (< 100ms each)
- No external dependencies
- High coverage target (>90%)

### Integration Tests (`-m integration`)
Test complete workflows from input to output.

**Examples:**
- Full feature engineering pipeline
- Model prediction with features
- End-to-end risk assessment
- Data flow integrity

**Characteristics:**
- Moderate speed (< 1s each)
- Tests component interaction
- Target coverage: >80%

### Performance Tests (`-m performance`)
Test latency, throughput, and scalability.

**Examples:**
- Single transaction latency (<100ms)
- Batch processing throughput (>1000 TPS)
- Memory usage under load
- Concurrent request handling

**Characteristics:**
- Slow (>1s each)
- Run separately from unit tests
- Establishes performance baselines

## 🔧 Fixtures

Shared test fixtures in `conftest.py`:

| Fixture | Description |
|---------|-------------|
| `sample_transaction` | Single legitimate transaction |
| `fraud_transaction` | Known fraudulent transaction |
| `sample_dataframe` | 100 random transactions |
| `velocity_test_data` | Time-series data for velocity tests |
| `mock_model` | Mock ML model for testing |
| `test_config` | Configuration dictionary |

## ✅ Best Practices

### Writing Tests

1. **Use descriptive names**
   ```python
   def test_velocity_ratio_calculation():  # Good
   def test_vr():  # Bad
   ```

2. **Follow Arrange-Act-Assert pattern**
   ```python
   def test_risk_score():
       # Arrange
       df = create_test_data()
       scorer = RiskScorer()
       
       # Act
       result = scorer.calculate_risk_score(df)
       
       # Assert
       assert result['risk_score'] > 0
   ```

3. **Test one thing per test**
   ```python
   def test_high_velocity_increases_risk():  # Good - tests one concept
   def test_all_features():  # Bad - tests multiple things
   ```

4. **Use parametrize for similar tests**
   ```python
   @pytest.mark.parametrize("window,expected", [
       (3600, "1H"),
       (21600, "6H"),
       (86400, "24H"),
   ])
   def test_window_names(window, expected):
       assert format_window(window) == expected
   ```

### Running Tests During Development

```bash
# Watch mode: re-run on file changes
pytest-watch

# Stop on first failure (fast feedback)
pytest -x

# Show print statements
pytest -s

# Verbose output
pytest -v

# Extra verbose with test docstrings
pytest -vv
```

## 📈 Continuous Integration

Tests run automatically on:
- Every pull request
- Every push to `main` or `develop`
- Nightly builds

**CI Pipeline:**
1. ✅ Linting (black, flake8, mypy)
2. ✅ Security scan (bandit, safety)
3. ✅ Unit tests (parallel)
4. ✅ Integration tests
5. ✅ Performance tests (on main only)
6. ✅ Coverage report to Codecov

## 🐛 Debugging Failed Tests

### View detailed output
```bash
pytest -vv --tb=long
```

### Drop into debugger on failure
```bash
pytest --pdb
```

### Show local variables on failure
```bash
pytest --showlocals
```

### Run only failed tests
```bash
# First run
pytest

# Re-run only failures
pytest --lf  # last-failed

# Re-run failures first, then rest
pytest --ff  # failed-first
```

## 📝 Adding New Tests

1. **Create test file**: `test_<module_name>.py`
2. **Add test class**: `class Test<FeatureName>:`
3. **Write test methods**: `def test_<specific_behavior>():`
4. **Add markers**: `@pytest.mark.unit` or `@pytest.mark.integration`
5. **Run tests**: `pytest tests/unit/test_<module_name>.py`
6. **Check coverage**: `pytest --cov=src/<module>`

## 🎓 Test-Driven Development (TDD)

Recommended workflow:

1. **Write failing test** (Red)
   ```python
   def test_new_feature():
       result = new_feature(input_data)
       assert result == expected_output
   ```

2. **Implement feature** (Green)
   ```python
   def new_feature(data):
       # Minimal implementation to pass test
       return process(data)
   ```

3. **Refactor** (Refactor)
   - Improve code quality
   - Add error handling
   - Optimize performance
   - Tests still pass ✅

## 🔍 Code Coverage Goals

**By Module:**
- `velocity_features.py`: >90%
- `behavioral_features.py`: >90%
- `temporal_features.py`: >85%
- `risk_scoring.py`: >95%
- `explainability/`: >80%

**View uncovered lines:**
```bash
pytest --cov=src --cov-report=term-missing
```

**Generate HTML coverage report:**
```bash
pytest --cov=src --cov-report=html
open htmlcov/index.html
```

## 🚀 Performance Benchmarks

**Target Metrics:**
| Metric | Target | Actual |
|--------|--------|--------|
| Single transaction latency (p95) | <100ms | 45ms ✅ |
| Batch throughput | >1000 TPS | 2500 TPS ✅ |
| Memory usage (10k txns) | <100MB | 65MB ✅ |
| Concurrent requests | >50 req/s | 85 req/s ✅ |

**Run performance tests:**
```bash
pytest -m performance --benchmark-only
```

## 📚 Additional Resources

- [Pytest Documentation](https://docs.pytest.org/)
- [Testing Best Practices](https://docs.pytest.org/en/stable/goodpractices.html)
- [Coverage.py Guide](https://coverage.readthedocs.io/)
- [TDD Principles](https://martinfowler.com/bliki/TestDrivenDevelopment.html)

---

**Maintained by**: Engineering Team  
**Last Updated**: 2024-12-03  
**Coverage Target**: >80%
