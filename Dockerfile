# Stage 17 Dockerfile for FraudGuard Prediction API
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FRAUDGUARD_MODEL_PATH=/app/artifacts/best_model_pipeline.joblib \
    FRAUDGUARD_METADATA_PATH=/app/artifacts/best_model_metadata.json

WORKDIR /app

# Install runtime Python dependencies first for better Docker layer caching
COPY requirements-api.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-api.txt

# Copy inference code and trained model artifacts
COPY src/ ./src/
COPY artifacts/best_model_pipeline.joblib ./artifacts/best_model_pipeline.joblib
COPY artifacts/best_model_metadata.json ./artifacts/best_model_metadata.json

# Run as non-root user for container security
RUN useradd --create-home --shell /bin/bash fraudguard && \
    chown -R fraudguard:fraudguard /app
USER fraudguard

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health').read()" || exit 1

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
