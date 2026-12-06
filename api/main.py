"""
Main FastAPI application for fraud detection service.

Provides REST API endpoints for:
- Real-time fraud prediction
- Batch prediction
- Explainability (local attribution summary)
- Health checks and Prometheus monitoring
"""

from contextlib import asynccontextmanager
import logging
import time
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
    PROMETHEUS_AVAILABLE = True
except ImportError:  # pragma: no cover
    PROMETHEUS_AVAILABLE = False
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"

    class _NoopMetric:
        def labels(self, **kwargs):
            return self

        def inc(self, amount: float = 1.0):
            return None

        def observe(self, value: float):
            return None

    def Counter(*args, **kwargs):
        return _NoopMetric()

    def Histogram(*args, **kwargs):
        return _NoopMetric()

    def generate_latest():
        return b""

try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded
    from slowapi.util import get_remote_address
    SLOWAPI_AVAILABLE = True
except ImportError:  # pragma: no cover
    SLOWAPI_AVAILABLE = False

    class RateLimitExceeded(Exception):
        pass

    class Limiter:
        def __init__(self, key_func=None):
            self.key_func = key_func

        def limit(self, rule: str) -> Callable:
            def decorator(func: Callable) -> Callable:
                return func
            return decorator

    def get_remote_address(request: Request) -> str:
        return "127.0.0.1"

    def _rate_limit_exceeded_handler(request: Request, exc: Exception):
        return JSONResponse(status_code=429, content={"error": "Rate limit exceeded"})

from api.auth import verify_api_key
from api.config import settings
from api.models import (
    BatchTransactionRequest,
    BatchTransactionResponse,
    ExplanationRequest,
    ExplanationResponse,
    HealthResponse,
    TransactionRequest,
    TransactionResponse,
)
from api.predictor import FraudPredictor

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

limiter = Limiter(key_func=get_remote_address)
predictor = FraudPredictor()

prediction_counter = Counter(
    "fraud_predictions_total",
    "Total number of fraud predictions",
    ["decision"],
)
prediction_latency = Histogram(
    "fraud_prediction_latency_seconds",
    "Prediction latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0],
)
error_counter = Counter(
    "fraud_api_errors_total",
    "Total number of API errors",
    ["error_type"],
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown lifecycle."""
    app.state.start_time = time.time()
    logger.info("Starting Fraud Detection API...")
    predictor.load_model()
    logger.info("Model initialization completed")
    yield
    logger.info("Shutting down Fraud Detection API...")


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time fraud detection with explainable AI",
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.state.start_time = time.time()
if SLOWAPI_AVAILABLE:
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "service": "Credit Card Fraud Detection API",
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint returning model readiness and uptime."""
    model_loaded = predictor.is_model_loaded()
    start_time = getattr(app.state, "start_time", time.time())
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        version=settings.app_version,
        uptime_seconds=round(max(0.0, time.time() - start_time), 2),
    )


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Expose Prometheus metrics with proper content type."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post(
    "/predict",
    response_model=TransactionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Prediction"],
)
@limiter.limit("100/minute")
async def predict_fraud(
    request: Request,
    transaction: TransactionRequest,
    api_key: str = Depends(verify_api_key),
):
    """Predict fraud for a single transaction."""
    start_time = time.perf_counter()
    try:
        result = predictor.predict_single(transaction.model_dump())
        elapsed = time.perf_counter() - start_time
        prediction_latency.observe(elapsed)
        prediction_counter.labels(decision=result["decision"]).inc()
        result["processing_time_ms"] = round(elapsed * 1000.0, 2)
        return TransactionResponse(**result)
    except Exception as e:
        error_counter.labels(error_type=type(e).__name__).inc()
        logger.error(f"Prediction error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed",
        )


@app.post(
    "/predict/batch",
    response_model=BatchTransactionResponse,
    status_code=status.HTTP_200_OK,
    tags=["Prediction"],
)
@limiter.limit("10/minute")
async def predict_fraud_batch(
    request: Request,
    batch_request: BatchTransactionRequest,
    api_key: str = Depends(verify_api_key),
):
    """Predict fraud for multiple transactions."""
    start_time = time.perf_counter()
    if len(batch_request.transactions) > settings.max_batch_size:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch size {len(batch_request.transactions)} exceeds maximum {settings.max_batch_size}",
        )

    try:
        transactions_data = [t.model_dump() for t in batch_request.transactions]
        results = predictor.predict_batch(transactions_data)
        elapsed = time.perf_counter() - start_time
        prediction_latency.observe(elapsed)

        for result in results:
            prediction_counter.labels(decision=result["decision"]).inc()

        return BatchTransactionResponse(
            predictions=[TransactionResponse(**r) for r in results],
            total_processed=len(results),
            processing_time_ms=round(elapsed * 1000.0, 2),
        )
    except Exception as e:
        error_counter.labels(error_type=type(e).__name__).inc()
        logger.error(f"Batch prediction error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch prediction failed",
        )


@app.post(
    "/explain",
    response_model=ExplanationResponse,
    status_code=status.HTTP_200_OK,
    tags=["Explainability"],
)
@limiter.limit("20/minute")
async def explain_prediction(
    request: Request,
    explanation_request: ExplanationRequest,
    api_key: str = Depends(verify_api_key),
):
    """Generate local feature attribution explanation for a transaction."""
    start_time = time.perf_counter()
    try:
        explanation = predictor.explain_prediction(
            transaction=explanation_request.transaction.model_dump(),
            method=explanation_request.method.value,
            num_features=explanation_request.num_features,
        )
        explanation["processing_time_ms"] = round((time.perf_counter() - start_time) * 1000.0, 2)
        return ExplanationResponse(**explanation)
    except Exception as e:
        error_counter.labels(error_type=type(e).__name__).inc()
        logger.error(f"Explanation error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Explanation generation failed",
        )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
            "path": str(request.url.path),
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions without leaking internal details."""
    logger.error(f"Unexpected error: {str(exc)}", exc_info=True)
    error_counter.labels(error_type="unexpected").inc()
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "path": str(request.url.path),
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        workers=settings.api_workers if not settings.debug else 1,
    )
