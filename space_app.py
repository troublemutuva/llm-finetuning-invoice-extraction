"""Entry point for the Hugging Face Gradio-SDK Space (ZeroGPU or CPU).

Hugging Face runs `python space_app.py`.

ZeroGPU rules this file follows:
1. `spaces` is imported FIRST, before Gradio/torch, so it can patch Gradio and register
   the @spaces.GPU function defined in app/backend.py.
2. The server starts immediately, so ZeroGPU's startup report is sent straight away.
   The model downloads and loads in a background thread (see app.main startup);
   /health shows "model_loaded": false until it is ready.

On Spaces the backend is `transformers` (base Qwen2.5-1.5B-Instruct + LoRA adapter):
no compiling, and generation runs on the ZeroGPU GPU.
"""

import os

if os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "true", "yes"):
    import spaces  # noqa: F401  (must come before gradio / torch)

os.environ.setdefault("LEDGERLM_BACKEND", "transformers")
# Hugging Face enables Gradio SSR, which starts a Node.js server on port 7860 and
# collides with uvicorn. Client-side rendering is fine for this app.
os.environ["GRADIO_SSR_MODE"] = "false"

import uvicorn  # noqa: E402

from app.main import app  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
