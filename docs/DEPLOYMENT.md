# 🚀 Deployment Guide

Complete guide for deploying the Credit Card Fraud Detection System to production environments.

---

## 📋 Table of Contents

1. [Quick Start with Docker](#quick-start-with-docker)
2. [Local Development Setup](#local-development-setup)
3. [Cloud Deployment](#cloud-deployment)
   - [AWS Deployment](#aws-deployment)
   - [Google Cloud Platform](#google-cloud-platform)
   - [Azure Deployment](#azure-deployment)
4. [Production Checklist](#production-checklist)
5. [Monitoring & Observability](#monitoring--observability)
6. [Scaling Strategies](#scaling-strategies)
7. [Security Best Practices](#security-best-practices)
8. [CI/CD Pipeline](#cicd-pipeline)

---

## 🐳 Quick Start with Docker

### Prerequisites
- Docker 20.10+ installed
- Docker Compose 2.0+ installed
- 4GB RAM minimum, 8GB recommended
- 10GB free disk space

### Single Command Deployment

```bash
# Clone repository
git clone https://github.com/yourusername/fraud-detection-system.git
cd fraud-detection-system

# Start all services
docker-compose up -d

# Check service status
docker-compose ps

# View logs
docker-compose logs -f fraud-api

# Access services:
# - API: http://localhost:8000
# - API Docs: http://localhost:8000/docs
# - Grafana: http://localhost:3000 (admin/admin)
# - Prometheus: http://localhost:9090
```

### Stop Services

```bash
# Stop all services
docker-compose down

# Stop and remove all data
docker-compose down -v
```

---

## 💻 Local Development Setup

### Python Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r src/feature_engineering/requirements.txt
pip install -r src/explainability/requirements.txt

# Install development dependencies
pip install pytest pytest-cov black flake8 mypy
```

### Environment Configuration

Create `.env` file:

```bash
# Application
APP_NAME=fraud-detection-api
APP_VERSION=1.0.0
LOG_LEVEL=INFO

# Model Configuration
MODEL_PATH=./models
MODEL_VERSION=v1
PREDICTION_THRESHOLD=0.7

# Database
POSTGRES_URL=postgresql://frauddb:fraudpass@localhost:5432/frauddetection

# Redis
REDIS_URL=redis://localhost:6379
REDIS_TTL=3600

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4
API_TIMEOUT=30

# Security
API_KEY_ENABLED=true
API_KEY_HEADER=X-API-Key
JWT_SECRET=your-secret-key-change-in-production
JWT_ALGORITHM=HS256
JWT_EXPIRY=3600

# Rate Limiting
RATE_LIMIT_ENABLED=true
RATE_LIMIT_PER_MINUTE=100
RATE_LIMIT_PER_HOUR=1000

# Monitoring
PROMETHEUS_ENABLED=true
SENTRY_DSN=https://your-sentry-dsn
```

### Run Development Server

```bash
# Install FastAPI and Uvicorn
pip install fastapi uvicorn[standard] pydantic

# Run with hot reload
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Run with multiple workers (production-like)
uvicorn api.main:app --workers 4 --host 0.0.0.0 --port 8000
```

---

## ☁️ Cloud Deployment

### AWS Deployment

#### Option 1: AWS ECS (Elastic Container Service)

**Architecture:**
```
Internet → ALB → ECS Fargate → RDS PostgreSQL
                            → ElastiCache Redis
                            → S3 (models)
                            → CloudWatch (logs)
```

**Deployment Steps:**

1. **Build and Push Docker Image to ECR**

```bash
# Authenticate to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin \
  123456789012.dkr.ecr.us-east-1.amazonaws.com

# Build image
docker build -t fraud-detection-api:latest .

# Tag image
docker tag fraud-detection-api:latest \
  123456789012.dkr.ecr.us-east-1.amazonaws.com/fraud-detection-api:latest

# Push to ECR
docker push 123456789012.dkr.ecr.us-east-1.amazonaws.com/fraud-detection-api:latest
```

2. **Create ECS Task Definition** (`ecs-task-definition.json`)

```json
{
  "family": "fraud-detection-api",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "1024",
  "memory": "2048",
  "containerDefinitions": [
    {
      "name": "fraud-api",
      "image": "123456789012.dkr.ecr.us-east-1.amazonaws.com/fraud-detection-api:latest",
      "portMappings": [
        {
          "containerPort": 8000,
          "protocol": "tcp"
        }
      ],
      "environment": [
        {"name": "MODEL_PATH", "value": "/app/models"},
        {"name": "LOG_LEVEL", "value": "INFO"}
      ],
      "secrets": [
        {"name": "POSTGRES_URL", "valueFrom": "arn:aws:secretsmanager:..."},
        {"name": "REDIS_URL", "valueFrom": "arn:aws:secretsmanager:..."}
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/fraud-detection-api",
          "awslogs-region": "us-east-1",
          "awslogs-stream-prefix": "ecs"
        }
      }
    }
  ]
}
```

3. **Deploy with AWS CLI**

```bash
# Create ECS cluster
aws ecs create-cluster --cluster-name fraud-detection-cluster

# Register task definition
aws ecs register-task-definition --cli-input-json file://ecs-task-definition.json

# Create ECS service
aws ecs create-service \
  --cluster fraud-detection-cluster \
  --service-name fraud-api-service \
  --task-definition fraud-detection-api \
  --desired-count 2 \
  --launch-type FARGATE \
  --network-configuration "awsvpcConfiguration={subnets=[subnet-xxx],securityGroups=[sg-xxx],assignPublicIp=ENABLED}" \
  --load-balancers "targetGroupArn=arn:aws:elasticloadbalancing:...,containerName=fraud-api,containerPort=8000"
```

4. **Infrastructure as Code (Terraform)**

```hcl
# main.tf
provider "aws" {
  region = "us-east-1"
}

module "fraud_detection" {
  source = "./modules/fraud-detection"
  
  vpc_id             = "vpc-xxx"
  subnet_ids         = ["subnet-xxx", "subnet-yyy"]
  ecs_cluster_name   = "fraud-detection-cluster"
  container_image    = "123456789012.dkr.ecr.us-east-1.amazonaws.com/fraud-detection-api:latest"
  desired_count      = 2
  cpu                = "1024"
  memory             = "2048"
  
  rds_instance_class = "db.t3.medium"
  redis_node_type    = "cache.t3.micro"
  
  tags = {
    Environment = "production"
    Project     = "fraud-detection"
  }
}
```

**Estimated Cost (us-east-1):**
- ECS Fargate (2 tasks, 1 vCPU, 2GB): ~$60/month
- RDS PostgreSQL (db.t3.medium): ~$70/month
- ElastiCache Redis (cache.t3.micro): ~$15/month
- ALB: ~$20/month
- **Total: ~$165/month**

#### Option 2: AWS Lambda (Serverless)

For lower traffic or cost-sensitive deployments:

```bash
# Install Serverless Framework
npm install -g serverless

# Create serverless.yml
cat > serverless.yml << EOF
service: fraud-detection-api

provider:
  name: aws
  runtime: python3.9
  region: us-east-1
  memorySize: 1024
  timeout: 30
  environment:
    MODEL_BUCKET: fraud-detection-models

functions:
  predict:
    handler: api/lambda_handler.predict
    events:
      - http:
          path: /predict
          method: post
    layers:
      - arn:aws:lambda:us-east-1:123456789012:layer:fraud-detection-deps:1
EOF

# Deploy
serverless deploy
```

**Estimated Cost:**
- Lambda (1M requests, 1GB RAM, 500ms avg): ~$20/month
- API Gateway: ~$3.50/month
- **Total: ~$25/month** (serverless = huge cost savings!)

---

### Google Cloud Platform

#### GCP Cloud Run (Recommended)

**Why Cloud Run?**
- Fully managed containers
- Auto-scaling to zero
- Pay per request
- Simple deployment

**Deployment:**

```bash
# Authenticate
gcloud auth login
gcloud config set project YOUR_PROJECT_ID

# Build with Cloud Build
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/fraud-detection-api

# Deploy to Cloud Run
gcloud run deploy fraud-detection-api \
  --image gcr.io/YOUR_PROJECT_ID/fraud-detection-api \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --max-instances 10 \
  --set-env-vars MODEL_PATH=/app/models \
  --set-secrets POSTGRES_URL=fraud-db-url:latest,REDIS_URL=redis-url:latest

# Get endpoint URL
gcloud run services describe fraud-detection-api --region us-central1 --format 'value(status.url)'
```

**Estimated Cost:**
- Cloud Run (1M requests, 2GB RAM): ~$30/month
- Cloud SQL (PostgreSQL, db-g1-small): ~$25/month
- Memorystore Redis (1GB): ~$40/month
- **Total: ~$95/month**

---

### Azure Deployment

#### Azure Container Instances

```bash
# Login to Azure
az login

# Create resource group
az group create --name fraud-detection-rg --location eastus

# Build and push to ACR
az acr create --resource-group fraud-detection-rg --name frauddetectionacr --sku Basic
az acr build --registry frauddetectionacr --image fraud-detection-api:latest .

# Deploy to ACI
az container create \
  --resource-group fraud-detection-rg \
  --name fraud-detection-api \
  --image frauddetectionacr.azurecr.io/fraud-detection-api:latest \
  --cpu 2 \
  --memory 4 \
  --registry-login-server frauddetectionacr.azurecr.io \
  --registry-username $(az acr credential show --name frauddetectionacr --query username -o tsv) \
  --registry-password $(az acr credential show --name frauddetectionacr --query passwords[0].value -o tsv) \
  --dns-name-label fraud-detection-api \
  --ports 8000 \
  --environment-variables MODEL_PATH=/app/models LOG_LEVEL=INFO
```

**Estimated Cost:**
- ACI (2 vCPU, 4GB RAM): ~$75/month
- Azure Database for PostgreSQL: ~$60/month
- Azure Cache for Redis: ~$20/month
- **Total: ~$155/month**

---

## ✅ Production Checklist

### Before Deployment

- [ ] **Security**
  - [ ] Change all default passwords
  - [ ] Enable API key authentication
  - [ ] Configure rate limiting
  - [ ] Set up SSL/TLS certificates
  - [ ] Enable CORS properly
  - [ ] Review security group/firewall rules
  - [ ] Scan for vulnerabilities (`docker scan`)

- [ ] **Configuration**
  - [ ] Set environment variables
  - [ ] Configure secrets management
  - [ ] Set up database connection pooling
  - [ ] Configure Redis caching
  - [ ] Set appropriate timeouts
  - [ ] Configure logging levels

- [ ] **Testing**
  - [ ] Run all unit tests (`pytest`)
  - [ ] Run integration tests
  - [ ] Load test API endpoints
  - [ ] Test model predictions
  - [ ] Verify explainability works
  - [ ] Test monitoring/alerting

- [ ] **Monitoring**
  - [ ] Set up application logs
  - [ ] Configure metrics collection
  - [ ] Set up error tracking (Sentry)
  - [ ] Configure alerting rules
  - [ ] Set up uptime monitoring
  - [ ] Create dashboards

- [ ] **Documentation**
  - [ ] API documentation updated
  - [ ] Runbook for common issues
  - [ ] On-call procedures
  - [ ] Disaster recovery plan
  - [ ] Model versioning docs

### After Deployment

- [ ] **Validation**
  - [ ] Health check endpoint responds
  - [ ] Smoke test predictions
  - [ ] Verify monitoring data flowing
  - [ ] Check log aggregation
  - [ ] Test alerting

- [ ] **Performance**
  - [ ] Check response times (p50, p95, p99)
  - [ ] Verify throughput meets requirements
  - [ ] Monitor memory/CPU usage
  - [ ] Check database query performance
  - [ ] Review cache hit rates

---

## 📊 Monitoring & Observability

### Metrics to Track

**Application Metrics:**
```python
# Prometheus metrics
prediction_latency_seconds: histogram
prediction_requests_total: counter
prediction_errors_total: counter
model_confidence_score: histogram
fraud_detection_rate: gauge
false_positive_rate: gauge
```

**Infrastructure Metrics:**
- CPU utilization
- Memory usage
- Disk I/O
- Network bandwidth
- Container restarts

**Business Metrics:**
- Transactions processed per minute
- Fraud detected count
- False positives count
- Average risk score
- Decision distribution (approve/review/decline)

### Grafana Dashboards

Access dashboards at `http://localhost:3000`:

1. **System Overview**: CPU, memory, requests/sec
2. **ML Performance**: Prediction latency, confidence scores
3. **Business Metrics**: Fraud detection rate, false positives
4. **Explainability**: SHAP computation time, explanation requests

### Alerting Rules

**Critical Alerts** (PagerDuty/Slack):
- API down for >2 minutes
- Error rate >5%
- Prediction latency p95 >500ms
- Memory usage >90%

**Warning Alerts** (Email):
- Error rate >1%
- Prediction latency p95 >200ms
- Fraud detection rate drops >10%
- False positive rate increases >20%

---

## 📈 Scaling Strategies

### Horizontal Scaling

**Auto-scaling based on metrics:**

```yaml
# Kubernetes HPA
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: fraud-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: fraud-api
  minReplicas: 2
  maxReplicas: 20
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Pods
    pods:
      metric:
        name: http_requests_per_second
      target:
        type: AverageValue
        averageValue: "1000"
```

### Performance Optimization

**1. Model Optimization**
```python
# Use ONNX for faster inference
import onnxruntime as rt
sess = rt.InferenceSession("fraud_model.onnx")
predictions = sess.run(None, {"input": X})
```

**2. Caching Strategy**
```python
# Cache predictions for identical transactions (5 min TTL)
@cache(ttl=300)
def predict_fraud(transaction_hash: str, features: dict):
    return model.predict(features)
```

**3. Batch Processing**
```python
# Process multiple transactions together
@app.post("/predict/batch")
async def batch_predict(transactions: List[Transaction]):
    # Process in batches of 100
    results = []
    for batch in chunks(transactions, 100):
        batch_predictions = model.predict(batch)
        results.extend(batch_predictions)
    return results
```

### Capacity Planning

**Current Performance:**
- Single instance: 100 requests/sec
- Target: 10,000 requests/sec
- Required instances: 100

**Scaling Formula:**
```
Required Instances = (Peak RPS × Safety Factor) / Single Instance RPS
                   = (10,000 × 1.5) / 100
                   = 150 instances
```

---

## 🔒 Security Best Practices

### 1. API Authentication

```python
# API Key authentication
from fastapi import Security, HTTPException
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key")

async def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key not in valid_api_keys:
        raise HTTPException(status_code=403, detail="Invalid API Key")
    return api_key
```

### 2. Rate Limiting

```python
# Redis-based rate limiting
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/predict")
@limiter.limit("100/minute")
async def predict(request: Request, transaction: Transaction):
    # ... prediction logic
```

### 3. Input Validation

```python
# Pydantic models for validation
from pydantic import BaseModel, validator

class Transaction(BaseModel):
    amount: float
    time: int
    
    @validator('amount')
    def amount_must_be_positive(cls, v):
        if v <= 0:
            raise ValueError('amount must be positive')
        return v
```

### 4. Secrets Management

**AWS Secrets Manager:**
```python
import boto3

def get_secret(secret_name):
    client = boto3.client('secretsmanager')
    response = client.get_secret_value(SecretId=secret_name)
    return json.loads(response['SecretString'])

db_credentials = get_secret('fraud-detection/database')
```

---

## 🔄 CI/CD Pipeline

### GitHub Actions Workflow

```yaml
# .github/workflows/deploy.yml
name: Deploy Fraud Detection API

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.9'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install pytest pytest-cov black flake8
      
      - name: Run linters
        run: |
          black --check src/
          flake8 src/ --max-line-length=100
      
      - name: Run tests
        run: |
          pytest tests/ --cov=src --cov-report=xml
      
      - name: Upload coverage
        uses: codecov/codecov-action@v3

  build:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Build Docker image
        run: docker build -t fraud-detection-api:${{ github.sha }} .
      
      - name: Scan for vulnerabilities
        run: docker scan fraud-detection-api:${{ github.sha }}
      
      - name: Push to registry
        run: |
          echo ${{ secrets.DOCKER_PASSWORD }} | docker login -u ${{ secrets.DOCKER_USERNAME }} --password-stdin
          docker tag fraud-detection-api:${{ github.sha }} yourusername/fraud-detection-api:latest
          docker push yourusername/fraud-detection-api:latest

  deploy:
    needs: build
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
      - name: Deploy to production
        run: |
          # Add your deployment commands here
          # Example: kubectl apply -f k8s/ or terraform apply
```

---

## 🆘 Troubleshooting

### Common Issues

**1. High Memory Usage**
```bash
# Check memory usage
docker stats fraud-detection-api

# Solution: Increase memory limit or optimize model loading
docker-compose up -d --scale fraud-api=1 --memory=4g
```

**2. Slow Predictions**
```bash
# Profile prediction endpoint
python -m cProfile -o profile.stats api/main.py

# Analyze
python -c "import pstats; pstats.Stats('profile.stats').sort_stats('cumulative').print_stats(20)"
```

**3. Database Connection Errors**
```bash
# Check database connectivity
docker-compose exec fraud-api psql -h postgres -U frauddb -d frauddetection

# Reset connections
docker-compose restart postgres
```

---

## 📚 Additional Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Docker Best Practices](https://docs.docker.com/develop/dev-best-practices/)
- [AWS ECS Guide](https://docs.aws.amazon.com/ecs/)
- [Kubernetes Documentation](https://kubernetes.io/docs/)
- [Prometheus Monitoring](https://prometheus.io/docs/)

---

## 📞 Support

For deployment issues:
- 📧 Email: devops@yourcompany.com
- 💬 Slack: #fraud-detection-support
- 📖 Wiki: https://wiki.yourcompany.com/fraud-detection

---

**Last Updated**: 2024-12-03  
**Version**: 1.0.0  
**Maintained by**: DevOps Team
