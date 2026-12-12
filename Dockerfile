FROM python:3.12-slim

WORKDIR /app

# System dependencies for PyMuPDF and psycopg
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY schema.sql seed.py ./
COPY backend ./backend
COPY eval ./eval

# Ensure persistent runtime directories exist
RUN mkdir -p /app/data/chroma /app/data/uploads

ENV PYTHONUNBUFFERED=1 \
    PORT=8000 \
    CHROMA_PERSIST_DIR=/app/data/chroma \
    UPLOAD_DIR=/app/data/uploads \
    VISION_ENABLED=true \
    MAX_IMAGES_PER_PAPER=15

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health')" || exit 1

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
