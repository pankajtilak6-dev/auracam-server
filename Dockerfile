# ── AuraCam AI Server — Dockerfile ──────────────────────────────────────────
# Uses Python 3.11 slim for a lean image.
# OpenCV headless variant avoids libGL dependencies on headless cloud servers.

FROM python:3.11-slim

# Install system libs needed by OpenCV + icrawler
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgomp1 \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer-cached)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY *.py ./

# Create cache directories (Railway volumes can be mounted here)
RUN mkdir -p wireframe_cache search_cache

# Railway injects PORT env var; fall back to 8765 locally.
ENV SERVER_PORT=8765

EXPOSE 8765

CMD ["python", "main.py"]
