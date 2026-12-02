# 📊 Fraud Detection Dashboard

Interactive Streamlit dashboard for real-time fraud detection analysis and monitoring.

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements-dashboard.txt

# Or install all project dependencies
pip install -r requirements.txt
```

### Run the Dashboard

```bash
# Start the dashboard
streamlit run dashboard/app.py

# Dashboard will open at http://localhost:8501
```

### With API Backend

For full functionality, run the API alongside the dashboard:

```bash
# Terminal 1: Start API
uvicorn api.main:app --reload --port 8000

# Terminal 2: Start Dashboard
streamlit run dashboard/app.py
```

## 📱 Features

### 1. 🏠 Overview
**System-wide metrics and performance visualization**

- Key performance indicators (KPIs)
  - Fraud detection rate: 95.3%
  - False positive rate: 4.8%
  - Average response time: 45ms
  - Annual savings: $2.3M

- Transaction distribution by hour
- Risk level breakdown (pie chart)
- Model performance trends over time

**Use Case:** Executive dashboard for stakeholders

---

### 2. 🔍 Single Transaction Prediction
**Real-time fraud detection for individual transactions**

**Features:**
- Three input methods:
  - Manual entry (amount, time)
  - Generate random sample
  - Upload JSON file

- Real-time prediction results:
  - Risk score gauge (0-100)
  - Fraud probability percentage
  - Risk level (LOW/MEDIUM/HIGH/CRITICAL)
  - Decision (APPROVE/REVIEW/DECLINE)
  - Processing time

**Use Case:** Customer service reps, fraud analysts

**Example:**
```
1. Click "Generate Sample"
2. Click "Predict Fraud"
3. View results in <50ms
```

---

### 3. 📊 Batch Analysis
**Process multiple transactions simultaneously**

**Features:**
- CSV file upload (up to 1000 transactions)
- Batch processing with progress indicator
- Results summary table
- Statistical analysis:
  - Total transactions processed
  - Fraud detection count & percentage
  - Average risk score
  - Processing time

- Visualizations:
  - Risk distribution bar chart
  - Fraud probability histogram

**Use Case:** Nightly transaction review, audit reports

**Supported Format:**
```csv
Time,Amount,V1,V2,...,V28
100,149.62,-1.359807,-0.072781,...,-0.021053
200,2.69,1.191857,0.266151,...,0.014724
```

---

### 4. 💡 Explainability
**Understand model predictions with SHAP/LIME**

**Features:**
- Choose explanation method:
  - SHAP (game theory-based)
  - LIME (local linear approximations)

- Adjust number of features (5-20)
- Visualizations:
  - Feature importance waterfall chart
  - Contribution to fraud score
  - Color-coded positive/negative impacts

- Human-readable explanation text
- Feature details table

**Use Case:** Regulatory compliance, customer disputes, model debugging

**Example Output:**
```
"This transaction was classified as legitimate (probability: 5.23%). 
The most important factor was v14 (value: -0.3112, contribution: -0.15)."
```

---

### 5. 📈 Metrics & Monitoring
**Real-time system health and business impact**

**System Metrics:**
- Requests per second
- Average latency (p50, p95, p99)
- Error rate
- Active users

**Business Metrics:**
- Fraud prevented ($ amount)
- Cases detected
- ROI waterfall chart:
  - Fraud prevented: $2.3M
  - False positive cost: -$43K
  - Operational cost: -$100K
  - Net savings: $2.157M

**Latency Chart:**
- Last 60 minutes
- P50, P95, P99 percentiles
- Real-time updates

**Use Case:** DevOps, SRE, management reporting

---

## 🎨 Screenshots

### Overview Dashboard
```
┌─────────────────────────────────────────────────┐
│  🛡️ Credit Card Fraud Detection Dashboard      │
├─────────────────────────────────────────────────┤
│                                                 │
│  Fraud Detection: 95.3% ↑  FPR: 4.8% ↓        │
│  Response Time: 45ms ↓     Savings: $2.3M ↑    │
│                                                 │
│  [Transaction Distribution Chart]               │
│  [Risk Level Pie Chart]                        │
│  [Performance Trend Line Chart]                │
│                                                 │
└─────────────────────────────────────────────────┘
```

### Single Prediction
```
┌──────────────────┬──────────────────────────────┐
│  Input           │  Results                     │
├──────────────────┼──────────────────────────────┤
│  Amount: 149.62  │  ┌─────────────────────┐    │
│  Time: 100       │  │  Risk Score: 25.3   │    │
│                  │  │  [Gauge Chart]      │    │
│  [Generate]      │  └─────────────────────┘    │
│  [Predict]       │                              │
│                  │  ✅ LEGITIMATE               │
│  [Transaction    │  Decision: APPROVE           │
│   Data Table]    │  Confidence: 95.2%           │
│                  │  Latency: 45.3ms             │
└──────────────────┴──────────────────────────────┘
```

---

## 🛠️ Configuration

### Environment Variables

Create `.env` file in dashboard directory:

```bash
# API Configuration
API_URL=http://localhost:8000
API_KEY=dev-key-12345

# Dashboard Settings
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=localhost
```

### Streamlit Configuration

Create `.streamlit/config.toml`:

```toml
[server]
port = 8501
enableCORS = false
enableXsrfProtection = true

[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
font = "sans serif"

[browser]
gatherUsageStats = false
```

---

## 🚀 Deployment

### Local Development

```bash
streamlit run dashboard/app.py --server.port 8501
```

### Docker Deployment

```bash
# Build image
docker build -t fraud-dashboard -f dashboard/Dockerfile .

# Run container
docker run -p 8501:8501 fraud-dashboard
```

### Cloud Deployment

**Streamlit Community Cloud:**
1. Push to GitHub
2. Connect repository at share.streamlit.io
3. Deploy with one click

**Heroku:**
```bash
heroku create fraud-detection-dashboard
git push heroku main
```

**AWS/GCP/Azure:**
See deployment guide in `docs/DEPLOYMENT.md`

---

## 📊 Data Sources

### Mock Data
Dashboard includes sample data generators for demonstration:
- Random transactions
- Simulated predictions
- Historical performance metrics

### Live Data
Connect to real data sources:
- API endpoints (`/predict`, `/explain`)
- PostgreSQL database
- Prometheus metrics

**Configuration:**
```python
# In dashboard/app.py
API_URL = os.getenv("API_URL", "http://localhost:8000")
DB_URL = os.getenv("POSTGRES_URL", "postgresql://...")
```

---

## 🎯 Use Cases

### 1. Executive Presentation
**Audience:** C-suite, investors, board members

**Pages to show:**
- Overview (high-level metrics)
- Metrics & Monitoring (ROI analysis)

**Key talking points:**
- 95%+ fraud detection rate
- $2.3M annual savings
- <100ms response time
- Real-time processing capability

---

### 2. Customer Service
**Audience:** Support representatives

**Pages to use:**
- Single Prediction
- Explainability

**Workflow:**
1. Customer calls about declined transaction
2. Enter transaction details
3. View prediction and explanation
4. Explain decision to customer in plain English

---

### 3. Fraud Analyst Review
**Audience:** Fraud investigators

**Pages to use:**
- Batch Analysis
- Explainability

**Workflow:**
1. Upload daily transactions CSV
2. Review flagged transactions
3. Investigate high-risk cases
4. Use explanations to validate decisions

---

### 4. Model Monitoring
**Audience:** Data scientists, ML engineers

**Pages to use:**
- Metrics & Monitoring
- Overview (performance trends)

**Monitoring:**
- Model drift detection
- Performance degradation
- Error rate spikes
- Latency increases

---

## 🧪 Testing

### Manual Testing

```bash
# Start dashboard
streamlit run dashboard/app.py

# Test scenarios:
# 1. Generate sample transactions
# 2. Test all navigation pages
# 3. Upload sample CSV
# 4. Generate explanations
# 5. Check responsive design
```

### Automated Testing

```bash
# Install test dependencies
pip install pytest selenium

# Run dashboard tests
pytest tests/dashboard/
```

---

## 🎓 Learning Resources

### Streamlit Documentation
- [Streamlit Docs](https://docs.streamlit.io/)
- [Plotly Charts](https://plotly.com/python/)
- [Dashboard Layouts](https://docs.streamlit.io/library/api-reference/layout)

### Customization
- Modify colors in CSS section
- Add new pages in main() function
- Integrate additional data sources
- Add authentication (streamlit-authenticator)

---

## 📝 Troubleshooting

### Common Issues

**Dashboard won't start:**
```bash
# Check port availability
lsof -i :8501

# Use different port
streamlit run dashboard/app.py --server.port 8502
```

**API connection errors:**
```bash
# Verify API is running
curl http://localhost:8000/health

# Check API_URL in dashboard
echo $API_URL
```

**Visualization errors:**
```bash
# Update plotly
pip install --upgrade plotly

# Clear cache
streamlit cache clear
```

---

## 🤝 Contributing

Enhancements welcome:
- Additional visualizations
- New analysis pages
- Performance optimizations
- Mobile responsiveness
- Dark mode theme

---

## 📧 Support

**Issues:** Open GitHub issue  
**Questions:** Email support@fraud-detection.com  
**Documentation:** See main README.md

---

**Version:** 1.0.0  
**Last Updated:** 2024-12-03  
**Maintained by:** Dashboard Team
