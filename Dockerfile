# LedgerLM serving image: FastAPI + Gradio + llama.cpp (CPU)
# Works on Hugging Face Spaces (Docker SDK, port 7860), AWS, Render, or locally.
FROM python:3.11-slim

# Build tools for llama-cpp-python (compiled from source; portable CPU flags so the
# binary built on one machine runs on another).
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git curl \
    && rm -rf /var/lib/apt/lists/*
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_BLAS=OFF" \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# Hugging Face Spaces runs containers as uid 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements-base.txt .
RUN pip install -r requirements-base.txt llama-cpp-python==0.3.38

COPY --chown=user . .
USER user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PORT=7860 \
    MODEL_REPO=TroubleMutuva/ledgerlm-qwen2.5-1.5b-GGUF \
    LEDGERLM_BACKEND=llamacpp \
    MODEL_FILE=*Q4_K_M.gguf

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs http://localhost:${PORT}/health || exit 1
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
