FROM python:3.12-slim

WORKDIR /app

# System dependencies for PyMuPDF and psycopg
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Install CPU-only PyTorch first to avoid ~2GB CUDA libraries on Render Free (512 MB RAM)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir -r requirements.txt

ENV HF_HOME=/app/.hf_cache \
    HF_HUB_DISABLE_TELEMETRY=1

# Pre-cache default SentenceTransformer weights at image build time so the first upload never stalls downloading
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2', device='cpu')"

COPY schema.sql seed.py ./
COPY backend ./backend
COPY eval ./eval

# Ensure persistent runtime directories exist
RUN mkdir -p /app/data/chroma /app/data/uploads /tmp/chroma /tmp/uploads

ENV PYTHONUNBUFFERED=1 \
    PORT=10000 \
    WEB_CONCURRENCY=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    ANONYMIZED_TELEMETRY=False \
    CHROMA_PERSIST_DIR=/app/data/chroma \
    UPLOAD_DIR=/app/data/uploads \
    VISION_ENABLED=true \
    MAX_IMAGES_PER_PAPER=15 \
    MAX_PDF_SIZE_MB=25 \
    MAX_PDF_PAGES=80 \
    MAX_IMAGE_DIMENSION=1280

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"10000\")}/health')" || exit 1

CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers ${WEB_CONCURRENCY:-1}"]
