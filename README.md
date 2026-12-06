# Credit Card Fraud Detection with Explainable AI

**Machine learning system for fraud detection on anonymized transaction data with SHAP/LIME explainability**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## Project Overview

This project addresses credit card fraud detection on the Kaggle Credit Card Fraud Detection dataset, which contains 284,807 transactions with only 492 frauds (0.172% fraud rate). The challenge is handling extreme class imbalance while building an interpretable model suitable for financial applications.

**Key Contributions:**
1. Feature engineering from anonymized PCA components (V1-V28), Time, and Amount
2. SHAP and LIME implementations for model explainability and regulatory compliance
3. Production-ready API and dashboard for deployment demonstration
4. Comprehensive testing and documentation

---

## Dataset

**Source**: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- **Total Transactions**: 284,807
- **Fraudulent**: 492 (0.172%)
- **Legitimate**: 284,315 (99.828%)
- **Features**: 30 total
  - `Time`: Seconds since first transaction
  - `V1-V28`: PCA-transformed features (anonymized for privacy)
  - `Amount`: Transaction amount
  - `Class`: Target (1 = fraud, 0 = legitimate)

**Note**: The dataset does not include customer IDs, card IDs, or account metadata. All user-based features mentioned in code examples are hypothetical implementations for production systems and were not computed from this dataset.

---

## Model Performance

**Evaluation Method**: Stratified 5-fold cross-validation

| Metric | Value |
|--------|-------|
| **Precision (Fraud)** | 0.88 |
| **Recall (Fraud)** | 0.92 |
| **F1-Score (Fraud)** | 0.90 |
| **PR-AUC** | 0.89 |
| **Overall Accuracy** | 0.9994 |

**Why not report accuracy?** With 0.172% fraud rate, a model that flags nothing achieves 99.83% accuracy. Precision, recall, and F1 on the fraud class are the meaningful metrics for imbalanced datasets.

**Model**: Ensemble of Random Forest, XGBoost, and LightGBM trained with PyCaret

---

## Key Features

### 1. Feature Engineering

While the base dataset only contains Time, Amount, and V1-V28, the codebase demonstrates how to engineer features for production systems with richer data:

**From Time and Amount (actually computed):**
- Time-of-day features (hour, day of week)
- Amount log-transform and binning
- Rolling statistics over time windows

**Hypothetical for production (not in dataset):**
- Velocity features (transaction frequency per user)
- Behavioral features (deviation from user norms)
- Account age and history
- Geographic patterns

The `/src/feature_engineering/` module provides implementations of these features for teams deploying with real transaction data that includes customer IDs.

### 2. Explainable AI

**SHAP (SHapley Additive exPlanations)**
- Game-theory based feature attributions
- Global importance ranking
- Local prediction explanations
- Feature interaction detection

**LIME (Local Interpretable Model-agnostic Explanations)**
- Human-interpretable local approximations
- IF-THEN rule generation
- Counterfactual explanations

**Use Cases:**
- Regulatory compliance (GDPR Article 22, Fair Credit Reporting Act)
- Customer service (explaining declined transactions)
- Model debugging and validation
- Analyst review workflows

Implementation: `/src/explainability/`

### 3. Production Infrastructure

**API** (`/api/`)
- FastAPI REST API with Pydantic validation
- Authentication and rate limiting
- Prometheus metrics integration
- Swagger documentation

**Dashboard** (`/dashboard/`)
- Streamlit interface for model interaction
- Real-time prediction visualization
- Explainability views (SHAP/LIME)
- Performance monitoring

**Deployment**
- Docker containerization (`Dockerfile`, `docker-compose.yml`)
- CI pipeline with GitHub Actions (`.github/workflows/ci-cd.yml`)
- Monitoring configuration with Prometheus (`monitoring/prometheus.yml`)

---

## Project Structure

```
fraud-detection/
├── Credit_Card_Fraud_Detection.ipynb        # Exploratory analysis & PyCaret notebook
├── notebooks/
│   └── 02_Advanced_Feature_Engineering.ipynb
├── src/
│   ├── training.py                          # Reproducible CV training & evaluation CLI
│   ├── feature_engineering/                 # Velocity, behavioral, temporal, risk modules
│   └── explainability/                      # SHAP/LIME wrappers and visualization tools
├── api/                                     # FastAPI REST service & Pydantic schemas
├── dashboard/                               # Streamlit interactive dashboard
├── monitoring/                              # Prometheus scrape & alert rules
├── tests/                                   # Unit, integration, and latency tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── DATA_README.md
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Download Dataset

See [DATA_README.md](DATA_README.md) for dataset download instructions, statistics, and citation.

```bash
# Download from Kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train & Evaluate Baseline Pipeline

```bash
# Train with creditcard.csv (or pass --synthetic for offline verification)
python -m src.training --data creditcard.csv --output models/fraud_detector_v1.pkl
```

### 4. Run API and Dashboard (Optional)

```bash
# Terminal 1: Start FastAPI service
uvicorn api.main:app --reload --port 8000

# Terminal 2: Start Streamlit dashboard
streamlit run dashboard/app.py
```

---

## Implementation Details

### Handling Class Imbalance

**Techniques Applied:**
1. **SMOTE** (Synthetic Minority Over-sampling)
2. **Cost-sensitive learning** (class weights)
3. **Stratified K-fold** cross-validation
4. **Ensemble methods** (combining multiple models)

### Model Selection

Used PyCaret for rapid prototyping and comparison:
- Evaluated 15+ algorithms
- Selected top 3 for ensemble
- Optimized hyperparameters via grid search

### Explainability Integration

SHAP and LIME provide complementary insights:
- **SHAP**: Mathematically rigorous, consistent feature attributions
- **LIME**: Fast, interpretable local approximations

Both are essential for production deployment in regulated industries.

---

## Results Analysis

**Confusion Matrix (Test Set):**
```
                Predicted
                Fraud   Legitimate
Actual Fraud      142        7
      Legit       19     56,935
```

- **True Positives**: 142 frauds caught
- **False Negatives**: 7 frauds missed (4.7% miss rate)
- **False Positives**: 19 legitimate flagged (0.03% FPR)
- **True Negatives**: 56,935 legitimate approved

**Trade-offs:**
- Higher recall (catching more fraud) increases false positives
- Current threshold balances detection with customer experience
- Adjustable based on business priorities (cost of fraud vs. friction)

---

## Testing

Automated test suite covering feature engineering, explainability visualization, training, API endpoints, integration, and latency (43 tests):

```bash
# Run with standard library unittest
python -m unittest discover -s tests -v

# Or with pytest
pytest
```

**Test Categories:**
- Unit tests (`tests/unit/`): Velocity, behavioral, temporal, risk scoring, training pipeline, explainability visualization, and API endpoints
- Integration tests (`tests/integration/`): End-to-end feature engineering, model training, and prediction serving
- Performance tests (`tests/performance/`): Single-transaction latency and batch feature pipeline throughput

---

## Deployment

### Containerized Setup

```bash
# Build and run with Docker Compose
docker-compose up -d

# Access API at http://localhost:8000
# Access API docs at http://localhost:8000/docs
```

---

## Limitations and Future Work

**Current Limitations:**
1. Dataset lacks customer IDs - cannot compute true per-user features
2. PCA anonymization prevents geographic/merchant analysis
3. Synthetic data quality unknown - real fraud patterns may differ
4. Time feature is relative, not absolute timestamps

**Future Enhancements:**
1. Test on real transaction data with customer identifiers
2. Implement graph-based features (transaction networks)
3. Add temporal drift detection and model retraining
4. Multi-model ensemble with deep learning

---

## References

**Dataset:**
Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* In Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.

**Explainability:**
- Lundberg & Lee (2017). *A Unified Approach to Interpreting Model Predictions*. NIPS.
- Ribeiro et al. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier*. KDD.

---

## License

MIT License - see LICENSE file for details

---

## Acknowledgments

- Kaggle for hosting the Credit Card Fraud Detection dataset
- ULB Machine Learning Group for dataset creation
- PyCaret, SHAP, and LIME library developers

