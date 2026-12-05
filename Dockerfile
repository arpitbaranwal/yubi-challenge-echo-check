# Multi-stage offline-capable build for Echo-Check (Problem Statement 4)
# Stage 1: Install pinned CPU-only Python dependencies and pre-cache embedding model
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/models \
    SENTENCE_TRANSFORMERS_HOME=/opt/models \
    ECHO_CHECK_MODEL_DIR=/opt/models/all-MiniLM-L6-v2

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md LICENSE ./
COPY src/ ./src/

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.0" \
    && /opt/venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
    && /opt/venv/bin/pip install --no-deps .

# Pre-bake all-MiniLM-L6-v2 weights locally so runtime executes 100% offline
RUN /opt/venv/bin/python -c "\
from sentence_transformers import SentenceTransformer; \
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
model.save('/opt/models/all-MiniLM-L6-v2')"

# Stage 2: Minimal offline runtime image
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    HF_HOME=/opt/models \
    SENTENCE_TRANSFORMERS_HOME=/opt/models \
    ECHO_CHECK_MODEL_DIR=/opt/models/all-MiniLM-L6-v2 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    OFFLINE_MODE=1

WORKDIR /app

# libgomp1 is required at runtime by faiss-cpu on python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/models /opt/models
COPY policies/ ./policies/
COPY src/ ./src/
COPY tests/ ./tests/
COPY pyproject.toml requirements.txt README.md ./

RUN chown -R appuser:appuser /app /opt/models
USER appuser

EXPOSE 8000

CMD ["python", "-m", "src.main", "run", "--calls", "100000"]
