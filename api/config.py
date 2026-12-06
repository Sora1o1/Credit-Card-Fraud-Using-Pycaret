"""
Configuration settings for the fraud detection API.
"""

import os
from typing import List

from pydantic import BaseModel

try:
    from pydantic_settings import BaseSettings as _PydanticBaseSettings
    _HAS_PYDANTIC_SETTINGS = True
except ImportError:
    _PydanticBaseSettings = None
    _HAS_PYDANTIC_SETTINGS = False


class Settings(BaseModel):
    """Application settings with environment variable support."""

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
    api_keys: List[str] = ["dev-key-12345"]

    # Rate Limiting
    rate_limit_enabled: bool = True
    rate_limit_per_minute: int = 100
    rate_limit_per_hour: int = 1000

    # CORS
    cors_origins: List[str] = [
        "http://localhost:3000",
        "http://localhost:8000",
        "http://localhost:8501",
    ]

    # Redis (for caching and rate limiting)
    redis_url: str = "redis://localhost:6379"
    redis_ttl: int = 3600

    # Database (for audit trail)
    postgres_url: str = "postgresql://frauddb:fraudpass@localhost:5432/frauddetection"

    # Monitoring
    prometheus_enabled: bool = True
    sentry_dsn: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings with environment variable overrides."""
        overrides = {}
        env_map = {
            "APP_NAME": ("app_name", str),
            "APP_VERSION": ("app_version", str),
            "DEBUG": ("debug", lambda v: v.lower() in ("1", "true", "yes")),
            "LOG_LEVEL": ("log_level", str),
            "API_HOST": ("api_host", str),
            "API_PORT": ("api_port", int),
            "API_WORKERS": ("api_workers", int),
            "MAX_BATCH_SIZE": ("max_batch_size", int),
            "MODEL_PATH": ("model_path", str),
            "MODEL_THRESHOLD": ("model_threshold", float),
            "API_KEY_ENABLED": ("api_key_enabled", lambda v: v.lower() in ("1", "true", "yes")),
            "API_KEY_HEADER": ("api_key_header", str),
            "API_KEYS": ("api_keys", lambda v: [k.strip() for k in v.split(",") if k.strip()]),
            "REDIS_URL": ("redis_url", str),
            "POSTGRES_URL": ("postgres_url", str),
        }
        for env_key, (field_name, parser) in env_map.items():
            raw = os.getenv(env_key)
            if raw is not None:
                overrides[field_name] = parser(raw)
        return cls(**overrides)


settings = Settings.from_env()
