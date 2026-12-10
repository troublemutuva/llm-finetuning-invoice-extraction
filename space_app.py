"""Entry point for the Hugging Face Gradio-SDK Space.

Hugging Face runs `python space_app.py`. We load the model first (ZeroGPU wants the
model placed on "cuda" in the main process at startup), then start uvicorn ourselves so
the FastAPI routes (/extract, /health, /metrics, /docs, /app) are served alongside the
Gradio UI on port 7860.

On Spaces the default backend is `transformers` (base Qwen2.5-1.5B-Instruct + LoRA adapter):
no compiling, and generation runs on the ZeroGPU GPU when one is attached.
"""

import logging
import os

os.environ.setdefault("LEDGERLM_BACKEND", "transformers")

import uvicorn  # noqa: E402

from app.main import app, backend  # noqa: E402

if __name__ == "__main__":
    try:
        backend.load()
    except Exception as e:  # keep serving; /health shows the error and /extract returns 503
        logging.getLogger("ledgerlm").error("model load failed at startup: %s", e)
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
