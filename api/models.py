"""
Pydantic models for API request/response validation.
"""

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RiskLevel(str, Enum):
    """Risk level categories."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Decision(str, Enum):
    """Transaction decision types."""

    APPROVE = "APPROVE"
    REVIEW = "REVIEW"
    DECLINE = "DECLINE"


class ExplanationMethod(str, Enum):
    """Explanation method types."""

    SHAP = "shap"
    LIME = "lime"


class TransactionRequest(BaseModel):
    """Request model for single transaction prediction."""

    time: float = Field(..., description="Transaction timestamp in seconds")
    amount: float = Field(..., ge=0, description="Transaction amount")

    # PCA features V1-V28
    v1: float = Field(..., description="PCA feature V1")
    v2: float = Field(..., description="PCA feature V2")
    v3: float = Field(..., description="PCA feature V3")
    v4: float = Field(..., description="PCA feature V4")
    v5: float = Field(..., description="PCA feature V5")
    v6: float = Field(..., description="PCA feature V6")
    v7: float = Field(..., description="PCA feature V7")
    v8: float = Field(..., description="PCA feature V8")
    v9: float = Field(..., description="PCA feature V9")
    v10: float = Field(..., description="PCA feature V10")
    v11: float = Field(..., description="PCA feature V11")
    v12: float = Field(..., description="PCA feature V12")
    v13: float = Field(..., description="PCA feature V13")
    v14: float = Field(..., description="PCA feature V14")
    v15: float = Field(..., description="PCA feature V15")
    v16: float = Field(..., description="PCA feature V16")
    v17: float = Field(..., description="PCA feature V17")
    v18: float = Field(..., description="PCA feature V18")
    v19: float = Field(..., description="PCA feature V19")
    v20: float = Field(..., description="PCA feature V20")
    v21: float = Field(..., description="PCA feature V21")
    v22: float = Field(..., description="PCA feature V22")
    v23: float = Field(..., description="PCA feature V23")
    v24: float = Field(..., description="PCA feature V24")
    v25: float = Field(..., description="PCA feature V25")
    v26: float = Field(..., description="PCA feature V26")
    v27: float = Field(..., description="PCA feature V27")
    v28: float = Field(..., description="PCA feature V28")

    @field_validator("amount")
    @classmethod
    def amount_must_be_positive(cls, v: float) -> float:
        """Validate amount is non-negative."""
        if v < 0:
            raise ValueError("Amount must be non-negative")
        return v

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
                "v28": -0.021053,
            }
        }
    )


class TransactionResponse(BaseModel):
    """Response model for transaction prediction."""

    is_fraud: bool = Field(..., description="Fraud prediction (True/False)")
    fraud_probability: float = Field(..., ge=0, le=1, description="Fraud probability (0-1)")
    risk_score: float = Field(..., ge=0, le=100, description="Composite risk score (0-100)")
    risk_level: RiskLevel = Field(..., description="Risk level category")
    decision: Decision = Field(..., description="Recommended decision")
    confidence: float = Field(..., ge=0, le=100, description="Model confidence (0-100)")
    processing_time_ms: Optional[float] = Field(None, description="Processing time in milliseconds")


class BatchTransactionRequest(BaseModel):
    """Request model for batch transaction prediction."""

    transactions: List[TransactionRequest] = Field(
        ...,
        description="List of transactions to process",
        min_length=1,
        max_length=1000,
    )


class BatchTransactionResponse(BaseModel):
    """Response model for batch prediction."""

    predictions: List[TransactionResponse] = Field(..., description="Prediction results")
    total_processed: int = Field(..., description="Number of transactions processed")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")


class ExplanationRequest(BaseModel):
    """Request model for prediction explanation."""

    transaction: TransactionRequest = Field(..., description="Transaction to explain")
    method: ExplanationMethod = Field(
        ExplanationMethod.SHAP,
        description="Explanation method (shap or lime)",
    )
    num_features: int = Field(
        10,
        ge=1,
        le=30,
        description="Number of top features to include",
    )


class FeatureContribution(BaseModel):
    """Feature contribution in explanation."""

    feature: str = Field(..., description="Feature name")
    value: float = Field(..., description="Feature value")
    contribution: float = Field(..., description="Contribution to prediction")
    importance: float = Field(..., ge=0, le=1, description="Normalized importance (0-1)")


class ExplanationResponse(BaseModel):
    """Response model for prediction explanation."""

    top_features: List[FeatureContribution] = Field(..., description="Most important features")
    explanation_text: str = Field(..., description="Human-readable explanation")
    method: ExplanationMethod = Field(..., description="Explanation method used")
    processing_time_ms: Optional[float] = Field(None, description="Processing time in milliseconds")


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str = Field(..., description="Service status (healthy/degraded/unhealthy)")
    model_loaded: bool = Field(..., description="Whether ML model is loaded")
    version: str = Field(..., description="API version")
    uptime_seconds: float = Field(..., description="Service uptime in seconds")
