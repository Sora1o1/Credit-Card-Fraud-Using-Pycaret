# Fraud Detection API Documentation

Production-ready REST API for real-time credit card fraud detection with explainability.

## 🚀 Quick Start

### Start the API

```bash
# Install dependencies
pip install -r requirements-api.txt

# Run with Uvicorn
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Or run with Docker
docker-compose up fraud-api
```

### Access Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI JSON**: http://localhost:8000/openapi.json

## 📡 API Endpoints

### Health & Monitoring

#### `GET /health`
Health check endpoint for load balancers and monitoring.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "version": "1.0.0",
  "uptime_seconds": 3600.5
}
```

#### `GET /metrics`
Prometheus metrics for monitoring and alerting.

**Metrics exposed:**
- `fraud_predictions_total{decision="APPROVE|REVIEW|DECLINE"}` - Prediction counter
- `fraud_prediction_latency_seconds` - Latency histogram
- `fraud_api_errors_total{error_type="..."}` - Error counter

### Prediction Endpoints

#### `POST /predict`
Predict fraud for a single transaction.

**Rate Limit:** 100 requests/minute per IP

**Headers:**
```
X-API-Key: your-api-key
Content-Type: application/json
```

**Request Body:**
```json
{
  "time": 100,
  "amount": 149.62,
  "v1": -1.359807,
  "v2": -0.072781,
  "v3": 2.536347,
  ...
  "v28": -0.021053
}
```

**Response:**
```json
{
  "is_fraud": false,
  "fraud_probability": 0.0523,
  "risk_score": 25.3,
  "risk_level": "LOW",
  "decision": "APPROVE",
  "confidence": 95.2,
  "processing_time_ms": 45.3
}
```

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "X-API-Key: dev-key-12345" \
  -H "Content-Type: application/json" \
  -d '{
    "time": 100,
    "amount": 149.62,
    "v1": -1.359807, "v2": -0.072781, "v3": 2.536347,
    "v4": 1.378155, "v5": -0.338321, "v6": 0.462388,
    "v7": 0.239599, "v8": 0.098698, "v9": 0.363787,
    "v10": 0.090794, "v11": -0.551600, "v12": -0.617801,
    "v13": -0.991390, "v14": -0.311169, "v15": 1.468177,
    "v16": -0.470401, "v17": 0.207971, "v18": 0.025791,
    "v19": 0.403993, "v20": 0.251412, "v21": -0.018307,
    "v22": 0.277838, "v23": -0.110474, "v24": 0.066928,
    "v25": 0.128539, "v26": -0.189115, "v27": 0.133558,
    "v28": -0.021053
  }'
```

**Python Example:**
```python
import requests

url = "http://localhost:8000/predict"
headers = {
    "X-API-Key": "dev-key-12345",
    "Content-Type": "application/json"
}
transaction = {
    "time": 100,
    "amount": 149.62,
    "v1": -1.359807, "v2": -0.072781, "v3": 2.536347,
    # ... other features
    "v28": -0.021053
}

response = requests.post(url, headers=headers, json=transaction)
result = response.json()

print(f"Decision: {result['decision']}")
print(f"Risk Score: {result['risk_score']}")
print(f"Latency: {result['processing_time_ms']}ms")
```

---

#### `POST /predict/batch`
Predict fraud for multiple transactions (batch processing).

**Rate Limit:** 10 requests/minute per IP  
**Max Batch Size:** 1000 transactions

**Request Body:**
```json
{
  "transactions": [
    {
      "time": 100,
      "amount": 149.62,
      "v1": -1.359807,
      ...
      "v28": -0.021053
    },
    {
      "time": 200,
      "amount": 2.69,
      "v1": 1.191857,
      ...
      "v28": 0.014724
    }
  ]
}
```

**Response:**
```json
{
  "predictions": [
    {
      "is_fraud": false,
      "fraud_probability": 0.0523,
      "risk_score": 25.3,
      "risk_level": "LOW",
      "decision": "APPROVE",
      "confidence": 95.2
    },
    {
      "is_fraud": false,
      "fraud_probability": 0.0145,
      "risk_score": 12.8,
      "risk_level": "LOW",
      "decision": "APPROVE",
      "confidence": 97.1
    }
  ],
  "total_processed": 2,
  "processing_time_ms": 123.5
}
```

---

### Explainability Endpoints

#### `POST /explain`
Get explanation for a prediction using SHAP or LIME.

**Rate Limit:** 20 requests/minute per IP

**Request Body:**
```json
{
  "transaction": {
    "time": 100,
    "amount": 149.62,
    "v1": -1.359807,
    ...
    "v28": -0.021053
  },
  "method": "shap",
  "num_features": 10
}
```

**Response:**
```json
{
  "top_features": [
    {
      "feature": "v14",
      "value": -0.311169,
      "contribution": 0.15,
      "importance": 0.85
    },
    {
      "feature": "v17",
      "value": 0.207971,
      "contribution": -0.08,
      "importance": 0.42
    }
  ],
  "explanation_text": "This transaction was classified as legitimate primarily due to v14 value (-0.31) which decreases fraud risk by 15%.",
  "method": "shap",
  "processing_time_ms": 234.5
}
```

---

## 🔐 Authentication

The API uses API key authentication via the `X-API-Key` header.

### Development API Key
```
X-API-Key: dev-key-12345
```

### Production Setup

**Environment variable:**
```bash
export API_KEYS='["prod-key-1", "prod-key-2"]'
```

**Docker Compose:**
```yaml
environment:
  - API_KEYS=["prod-key-1", "prod-key-2"]
```

---

## 🚦 Rate Limiting

Rate limits prevent abuse and ensure fair usage:

| Endpoint | Rate Limit | Burst |
|----------|-----------|-------|
| `/predict` | 100/minute | 120 |
| `/predict/batch` | 10/minute | 15 |
| `/explain` | 20/minute | 25 |
| `/health` | Unlimited | - |

**Rate Limit Headers:**
```
X-RateLimit-Limit: 100
X-RateLimit-Remaining: 95
X-RateLimit-Reset: 1638360000
```

**Rate Limit Exceeded Response:**
```json
{
  "error": "Rate limit exceeded",
  "retry_after": 42
}
```

---

## 📊 Response Codes

| Code | Description |
|------|-------------|
| 200 | Success |
| 400 | Bad Request (invalid input) |
| 401 | Unauthorized (missing API key) |
| 403 | Forbidden (invalid API key) |
| 429 | Too Many Requests (rate limited) |
| 500 | Internal Server Error |
| 503 | Service Unavailable (model not loaded) |

---

## 🎯 Performance

**Target Metrics:**
- **Latency (p95):** < 100ms
- **Throughput:** > 1000 requests/second
- **Availability:** 99.9% uptime

**Actual Performance:**
- **Single prediction:** 45ms (p95)
- **Batch (100 txns):** 1.2s total, 12ms per transaction
- **Explanation:** 234ms (p95)

---

## 🔍 Monitoring

### Prometheus Metrics

Access metrics at `/metrics`:

```
# HELP fraud_predictions_total Total number of fraud predictions
# TYPE fraud_predictions_total counter
fraud_predictions_total{decision="APPROVE"} 1250
fraud_predictions_total{decision="REVIEW"} 42
fraud_predictions_total{decision="DECLINE"} 8

# HELP fraud_prediction_latency_seconds Prediction latency in seconds
# TYPE fraud_prediction_latency_seconds histogram
fraud_prediction_latency_seconds_bucket{le="0.01"} 500
fraud_prediction_latency_seconds_bucket{le="0.05"} 1200
fraud_prediction_latency_seconds_bucket{le="0.1"} 1290
...
```

### Grafana Dashboard

Import the included dashboard: `monitoring/grafana-dashboards/fraud-api.json`

**Key Panels:**
- Request rate (requests/sec)
- Latency percentiles (p50, p95, p99)
- Error rate (%)
- Decision distribution (pie chart)
- Throughput per endpoint (bar chart)

---

## 🐛 Error Handling

All errors return JSON with consistent format:

```json
{
  "error": "Error description",
  "status_code": 400,
  "path": "/predict",
  "timestamp": "2024-12-03T00:30:00Z"
}
```

**Common Errors:**

**Invalid Input:**
```json
{
  "error": "Validation error",
  "detail": [
    {
      "loc": ["body", "amount"],
      "msg": "field required",
      "type": "value_error.missing"
    }
  ]
}
```

**Model Not Loaded:**
```json
{
  "error": "Model not loaded",
  "status_code": 503
}
```

---

## 🔧 Configuration

Configure via environment variables or `.env` file:

```bash
# Application
APP_NAME=fraud-detection-api
LOG_LEVEL=INFO
DEBUG=false

# API
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4

# Model
MODEL_PATH=./models/fraud_detector_v1.pkl
MODEL_THRESHOLD=0.7

# Authentication
API_KEY_ENABLED=true
API_KEYS='["key1", "key2"]'

# Rate Limiting
RATE_LIMIT_PER_MINUTE=100

# Redis (caching)
REDIS_URL=redis://localhost:6379

# Database (audit trail)
POSTGRES_URL=postgresql://user:pass@localhost/frauddb
```

---

## 🧪 Testing

### Manual Testing

**Legitimate Transaction:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "X-API-Key: dev-key-12345" \
  -H "Content-Type: application/json" \
  -d @tests/fixtures/legitimate_transaction.json
```

**Fraudulent Transaction:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "X-API-Key: dev-key-12345" \
  -H "Content-Type: application/json" \
  -d @tests/fixtures/fraud_transaction.json
```

### Automated Tests

```bash
# Run API tests
pytest tests/api/

# Load testing with Locust
locust -f tests/load/locustfile.py --host=http://localhost:8000
```

---

## 📚 Additional Resources

- [API Architecture](../docs/ARCHITECTURE.md)
- [Deployment Guide](../docs/DEPLOYMENT.md)
- [Feature Engineering](../src/feature_engineering/README.md)
- [Explainability](../src/explainability/README.md)

---

**Version:** 1.0.0  
**Last Updated:** 2024-12-03  
**Maintained by:** Engineering Team
