# Multi-stage Docker build for fraud detection system
# Optimized for production deployment with minimal image size

# Stage 1: Builder - Install dependencies
FROM python:3.9-slim as builder

# Set working directory
WORKDIR /build

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
COPY src/feature_engineering/requirements.txt ./feature_requirements.txt
COPY src/explainability/requirements.txt ./explainability_requirements.txt

# Install Python dependencies in virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -r feature_requirements.txt && \
    pip install --no-cache-dir -r explainability_requirements.txt

# Stage 2: Runtime - Minimal production image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv

# Set environment variables
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PATH=/app/models \
    LOG_LEVEL=INFO

# Create non-root user for security
RUN useradd -m -u 1000 fraudapp && \
    mkdir -p /app/models /app/logs && \
    chown -R fraudapp:fraudapp /app

# Copy application code
COPY --chown=fraudapp:fraudapp src/ ./src/
COPY --chown=fraudapp:fraudapp models/ ./models/
COPY --chown=fraudapp:fraudapp api/ ./api/

# Switch to non-root user
USER fraudapp

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1

# Run application
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
