"""
Configuration settings for the fraud detection API.
"""

from pydantic import BaseSettings
from typing import List


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Application
    app_name: str = "fraud-detection-api"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"
    
    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4
    max_batch_size: int = 1000
    
    # Model Configuration
    model_path: str = "./models/fraud_detector_v1.pkl"
    model_threshold: float = 0.7
    
    # Authentication
    api_key_enabled: bool = True
    api_key_header: str = "X-API-Key"
    api_keys: List[str] = ["dev-key-12345"]  # In production, load from secure storage
    
    # Rate Limiting
    rate_limit_enabled: bool = True
    rate_limit_per_minute: int = 100
    rate_limit_per_hour: int = 1000
    
    # CORS
    cors_origins: List[str] = [
        "http://localhost:3000",
        "http://localhost:8000",
        "http://localhost:8501"  # Streamlit default
    ]
    
    # Redis (for caching and rate limiting)
    redis_url: str = "redis://localhost:6379"
    redis_ttl: int = 3600  # 1 hour
    
    # Database (for audit trail)
    postgres_url: str = "postgresql://frauddb:fraudpass@localhost:5432/frauddetection"
    
    # Monitoring
    prometheus_enabled: bool = True
    sentry_dsn: str = ""
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
