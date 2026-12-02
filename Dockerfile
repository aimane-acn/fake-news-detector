
FROM python:3.12.10-slim

# Application environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_SOURCE=huggingface \
    HF_MODEL_ID=aimane-acn/fake-news-distilbert-onnx \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PORT=8000

WORKDIR /app

# System dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgomp1 \
        ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Install lightweight inference dependencies
COPY requirements-render.txt .

RUN python -m pip install \
    --no-cache-dir \
    -r requirements-render.txt

# Copy application
COPY main_onnx.py .
COPY templates/ ./templates/

# Create Hugging Face cache directory
RUN mkdir -p /app/.cache/huggingface

# Download model during image build
RUN python -c "from huggingface_hub import hf_hub_download; import os; repo=os.environ['HF_MODEL_ID']; hf_hub_download(repo_id=repo, filename='model_quantized.onnx'); hf_hub_download(repo_id=repo, filename='vocab.txt')"

# Run as non-root user
RUN useradd --create-home --uid 10001 appuser && \
    chown -R appuser:appuser /app

# URL scraping configuration
ENV ENABLE_URL_SCRAPING=true \
    MAX_RESPONSE_SIZE_MB=5

USER appuser

EXPOSE 8000

# Start FastAPI
CMD ["sh", "-c", "exec python -m uvicorn main_onnx:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-concurrency 8"]
