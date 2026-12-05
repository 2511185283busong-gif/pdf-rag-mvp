FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# The default Linux PyTorch wheel bundles CUDA libraries, several GB that this
# CPU-only service never uses.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt requirements-semantic.txt requirements-backend.txt ./
RUN pip install -r requirements-semantic.txt -r requirements-backend.txt

COPY scripts/ scripts/
COPY backend/ backend/

# Switch to the unprivileged user before downloading, so the model cache belongs
# to the user the server runs as. Downloading as root and then running chown
# would copy the ~1 GB cache into another layer.
RUN useradd --create-home app && mkdir data .models && chown app data .models
USER app

# Download the models at build time, so a container starts without network access.
RUN python -c "from backend.pipeline import load_models; load_models(local_files_only=False)"

ENV HF_HUB_OFFLINE=1 \
    RAG_DB_PATH=/app/data/rag.db
VOLUME /app/data
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
