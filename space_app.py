"""Entry point for a Hugging Face Gradio-SDK Space (free CPU tier).

Hugging Face runs `python space_app.py`; we start uvicorn ourselves so the
FastAPI routes (/extract, /health, /metrics, /docs) are served alongside
the Gradio UI on port 7860.
"""

import os

import uvicorn

from app.main import app

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
