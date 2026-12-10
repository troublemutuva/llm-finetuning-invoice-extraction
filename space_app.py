"""Entry point for a Hugging Face Gradio-SDK Space.

Hugging Face runs `python space_app.py`; we start uvicorn ourselves so the
FastAPI routes (/extract, /health, /metrics, /docs) are served alongside
the Gradio UI on port 7860.

Works on both free hardware options:
- CPU basic: llama.cpp runs on the CPU.
- ZeroGPU:   the runtime expects at least one @spaces.GPU function, so we
             register a no-op one; inference still runs on CPU via llama.cpp.
"""

import os

import uvicorn

try:  # only present on ZeroGPU Spaces
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder() -> None:
        return None
except ImportError:
    pass

from app.main import app  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
