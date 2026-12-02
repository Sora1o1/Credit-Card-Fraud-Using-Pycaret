"""
Main FastAPI application for fraud detection service.

Provides REST API endpoints for:
- Real-time fraud prediction
- Batch prediction
- Explainability (SHAP/LIME)
- Health checks and monitoring
"""

from fastapi import FastAPI, HTTPException, Depends, status, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import time
from typing import List, Optional
import logging

from api.models import (
    TransactionRequest,
    TransactionResponse,
    BatchTransactionRequest,
    BatchTransactionResponse,
    HealthResponse,
    ExplanationRequest,
    ExplanationResponse
)
from api.auth import verify_api_key
from api.predictor import FraudPredictor
from api.config import settings

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)

# Initialize FastAPI app
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time fraud detection with explainable AI",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Add rate limiter to app
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus metrics
prediction_counter = Counter(
    'fraud_predictions_total',
    'Total number of fraud predictions',
    ['decision']
)
prediction_latency = Histogram(
    'fraud_prediction_latency_seconds',
    'Prediction latency in seconds',
    buckets=[0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0]
)
error_counter = Counter(
    'fraud_api_errors_total',
    'Total number of API errors',
    ['error_type']
)

# Initialize predictor
predictor = FraudPredictor()


@app.on_event("startup")
async def startup_event():
    """Initialize resources on startup."""
    logger.info("Starting Fraud Detection API...")
    predictor.load_model()
    logger.info("Model loaded successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup resources on shutdown."""
    logger.info("Shutting down Fraud Detection API...")


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "service": "Credit Card Fraud Detection API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint for monitoring.
    
    Returns service health status and model readiness.
    """
    model_loaded = predictor.is_model_loaded()
    
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        version="1.0.0",
        uptime_seconds=time.time() - app.state.start_time if hasattr(app.state, 'start_time') else 0
    )


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """
    Prometheus metrics endpoint.
    
    Returns metrics in Prometheus format for monitoring.
    """
    return generate_latest()


@app.post(
    "/predict",
    response_model=TransactionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Prediction"]
)
@limiter.limit("100/minute")
async def predict_fraud(
    request: Request,
    transaction: TransactionRequest,
    api_key: str = Depends(verify_api_key)
):
    """
    Predict fraud for a single transaction.
    
    **Rate Limit:** 100 requests per minute per IP
    
    **Request Body:**
    - time: Transaction timestamp (seconds)
    - amount: Transaction amount
    - v1-v28: PCA-transformed features
    
    **Response:**
    - is_fraud: Boolean prediction
    - fraud_probability: Probability score (0-1)
    - risk_score: Composite risk score (0-100)
    - risk_level: LOW/MEDIUM/HIGH/CRITICAL
    - decision: APPROVE/REVIEW/DECLINE
    - confidence: Model confidence (0-100)
    - processing_time_ms: Latency in milliseconds
    
    **Example:**
    ```json
    {
        "time": 100,
        "amount": 149.62,
        "v1": -1.359807, "v2": -0.072781, ...
    }
    ```
    """
    start_time = time.time()
    
    try:
        # Make prediction
        result = predictor.predict_single(transaction.dict())
        
        # Record metrics
        processing_time = (time.time() - start_time) * 1000
        prediction_latency.observe(time.time() - start_time)
        prediction_counter.labels(decision=result['decision']).inc()
        
        # Add processing time to result
        result['processing_time_ms'] = round(processing_time, 2)
        
        logger.info(
            f"Prediction completed: decision={result['decision']}, "
            f"risk_score={result['risk_score']:.2f}, "
            f"latency={processing_time:.2f}ms"
        )
        
        return TransactionResponse(**result)
        
    except Exception as e:
        error_counter.labels(error_type=type(e).__name__).inc()
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post(
    "/predict/batch",
    response_model=BatchTransactionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Prediction"]
)
@limiter.limit("10/minute")
async def predict_fraud_batch(
    request: Request,
    batch_request: BatchTransactionRequest,
    api_key: str = Depends(verify_api_key)
):
    """
    Predict fraud for multiple transactions (batch processing).
    
    **Rate Limit:** 10 requests per minute per IP
    
    **Request Body:**
    - transactions: Array of transaction objects (max 1000)
    
    **Response:**
    - predictions: Array of prediction results
    - total_processed: Number of transactions processed
    - processing_time_ms: Total latency in milliseconds
    
    **Example:**
    ```json
    {
        "transactions": [
            {"time": 100, "amount": 149.62, "v1": -1.359807, ...},
            {"time": 200, "amount": 2.69, "v1": 1.191857, ...}
        ]
    }
    ```
    """
    start_time = time.time()
    
    # Validate batch size
    if len(batch_request.transactions) > settings.max_batch_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch size {len(batch_request.transactions)} exceeds maximum {settings.max_batch_size}"
        )
    
    try:
        # Process batch
        transactions_data = [t.dict() for t in batch_request.transactions]
        results = predictor.predict_batch(transactions_data)
        
        # Record metrics
        processing_time = (time.time() - start_time) * 1000
        
        for result in results:
            prediction_counter.labels(decision=result['decision']).inc()
        
        logger.info(
            f"Batch prediction completed: {len(results)} transactions, "
            f"latency={processing_time:.2f}ms"
        )
        
        return BatchTransactionResponse(
            predictions=[TransactionResponse(**r) for r in results],
            total_processed=len(results),
            processing_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        error_counter.labels(error_type=type(e).__name__).inc()
        logger.error(f"Batch prediction error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


@app.post(
    "/explain",
    response_model=ExplanationResponse,
    status_code=status.HTTP_200_OK,
    tags=["Explainability"]
)
@limiter.limit("20/minute")
async def explain_prediction(
    request: Request,
    explanation_request: ExplanationRequest,
    api_key: str = Depends(verify_api_key)
):
    """
    Get explanation for a prediction using SHAP or LIME.
    
    **Rate Limit:** 20 requests per minute per IP
    
    **Request Body:**
    - transaction: Transaction data
    - method: "shap" or "lime"
    - num_features: Number of top features to include (default: 10)
    
    **Response:**
    - top_features: List of most important features with contributions
    - explanation_text: Human-readable explanation
    - method: Explanation method used
    
    **Example:**
    ```json
    {
        "transaction": {"time": 100, "amount": 149.62, ...},
        "method": "shap",
        "num_features": 10
    }
    ```
    """
    start_time = time.time()
    
    try:
        # Generate explanation
        explanation = predictor.explain_prediction(
            transaction=explanation_request.transaction.dict(),
            method=explanation_request.method,
            num_features=explanation_request.num_features
        )
        
        processing_time = (time.time() - start_time) * 1000
        explanation['processing_time_ms'] = round(processing_time, 2)
        
        logger.info(
            f"Explanation generated: method={explanation_request.method}, "
            f"latency={processing_time:.2f}ms"
        )
        
        return ExplanationResponse(**explanation)
        
    except Exception as e:
        error_counter.labels(error_type=type(e).__name__).inc()
        logger.error(f"Explanation error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Explanation generation failed: {str(e)}"
        )


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
            "path": str(request.url)
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.error(f"Unexpected error: {str(exc)}", exc_info=True)
    error_counter.labels(error_type="unexpected").inc()
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "message": str(exc),
            "path": str(request.url)
        }
    )


# Store app start time
@app.on_event("startup")
async def set_start_time():
    """Record app start time for uptime calculation."""
    app.state.start_time = time.time()


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        workers=settings.api_workers if not settings.debug else 1
    )
