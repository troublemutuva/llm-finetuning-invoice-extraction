"""LedgerLM API + demo UI.

Routes
  GET  /health    liveness + whether the model is loaded
  POST /extract   {"text": "..."} -> validated JSON extraction
  GET  /metrics   Prometheus metrics (latency, tokens, failures)
  GET  /docs      OpenAPI docs
  /               Gradio demo (paste text or upload a PDF)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

import gradio as gr
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field, ValidationError

from app.backend import ModelUnavailable, get_backend
from ledgerlm import __version__
from ledgerlm.metrics import parse_json
from ledgerlm.prompts import build_messages
from ledgerlm.schema import Extraction
from ledgerlm.summary import details_table, items_table, summary_markdown

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ledgerlm")

MAX_ATTEMPTS = 2

REQUESTS = Counter("ledgerlm_requests_total", "Extraction requests", ["outcome"])
LATENCY = Histogram("ledgerlm_latency_seconds", "End-to-end extraction latency",
                    buckets=(0.5, 1, 2, 5, 10, 20, 40, 60, 120))
TOKENS = Counter("ledgerlm_tokens_total", "Tokens processed", ["kind"])
RETRIES = Counter("ledgerlm_retries_total", "Extra attempts after schema failure")

backend = get_backend()


class ExtractRequest(BaseModel):
    text: str = Field(min_length=20, max_length=20000, description="Raw document text (OCR or PDF text)")


class ExtractResponse(BaseModel):
    data: Extraction
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    attempts: int
    model: str


def run_extraction(text: str) -> ExtractResponse:
    t0 = time.perf_counter()
    messages = build_messages(text)
    p_tok = c_tok = 0
    last_err = "no output"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            gen = backend.generate(messages, temperature=0.0 if attempt == 1 else 0.3)
        except ModelUnavailable as e:
            REQUESTS.labels("unavailable").inc()
            raise HTTPException(status_code=503, detail=str(e)[:500]) from e
        p_tok += gen.prompt_tokens
        c_tok += gen.completion_tokens
        obj = parse_json(gen.text)
        try:
            if obj is None:
                raise ValueError("output is not a JSON object")
            data = Extraction.model_validate(obj)
            elapsed = time.perf_counter() - t0
            LATENCY.observe(elapsed)
            TOKENS.labels("prompt").inc(p_tok)
            TOKENS.labels("completion").inc(c_tok)
            REQUESTS.labels("ok").inc()
            return ExtractResponse(
                data=data, latency_ms=int(elapsed * 1000), prompt_tokens=p_tok,
                completion_tokens=c_tok, attempts=attempt, model=backend.name,
            )
        except (ValidationError, ValueError) as e:
            last_err = str(e)
            log.warning("attempt %d failed validation: %s", attempt, last_err[:300])
            if attempt < MAX_ATTEMPTS:
                RETRIES.inc()
                # Self-correction: show the model its output and the validation error.
                messages = build_messages(text) + [
                    {"role": "assistant", "content": gen.text},
                    {"role": "user", "content": f"That JSON failed validation: {last_err[:500]}. "
                                                "Return the corrected JSON object only."},
                ]
    REQUESTS.labels("failed").inc()
    raise HTTPException(status_code=422, detail=f"Extraction failed schema validation: {last_err[:500]}")


app = FastAPI(title="LedgerLM", version=__version__,
              description="Fine-tuned Qwen2.5-1.5B (QLoRA) for Mauritian financial document extraction")

# Let the mobile web app call the API from another origin (e.g. GitHub Pages).
# Public, credential-free API, so any origin may call it unless CORS_ORIGINS narrows it.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["content-type"],
)


def _warm_up() -> None:
    try:
        backend.load()
        log.info("model loaded (%s)", backend.name)
    except Exception as e:  # keep serving; /health shows the error
        log.error("model load failed: %s", e)


@app.on_event("startup")
def _start_warm_up() -> None:
    # Load the model in the background so /health answers immediately on cold start.
    threading.Thread(target=_warm_up, daemon=True).start()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": backend.loaded, "backend": backend.name,
            "load_error": backend.load_error, "version": __version__}


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest) -> ExtractResponse:
    return run_extraction(req.text)


app.mount("/metrics", make_asgi_app())

# Mobile web app (camera + on-device OCR) at /app. Mounted before Gradio, which takes "/".
WEB_DIR = Path(__file__).resolve().parents[1] / "web"
if WEB_DIR.is_dir():
    app.mount("/app", StaticFiles(directory=WEB_DIR, html=True), name="mobile-app")

# ---------------- Gradio demo ----------------
EXAMPLES_FILE = Path(__file__).with_name("examples.json")
EXAMPLES = json.loads(EXAMPLES_FILE.read_text()) if EXAMPLES_FILE.exists() else []


def _pdf_text(path: str) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


ITEM_HEADERS = ["Item", "Qty", "Unit price", "Amount"]
DETAIL_HEADERS = ["Field", "Value"]


def ui_extract(text: str, file):
    """Returns: summary markdown, items table, details table, raw JSON, status line."""
    empty = ("", [], [], {})
    if file is not None:
        path = file if isinstance(file, str) else file.name
        text = _pdf_text(path) if path.lower().endswith(".pdf") else Path(path).read_text(errors="ignore")
    if not text or len(text.strip()) < 20:
        return (*empty, "Paste a document or upload a PDF/TXT file.")
    try:
        r = run_extraction(text)
    except HTTPException as e:
        return (*empty, f"❌ {e.detail}")
    d = r.data.model_dump()
    status = (f"✅ {r.latency_ms / 1000:.1f} s · {r.prompt_tokens}+{r.completion_tokens} tokens · "
              f"attempts: {r.attempts} · validated (subtotal + VAT = total)")
    return summary_markdown(d), items_table(d), details_table(d), d, status


with gr.Blocks(title="LedgerLM") as demo:
    gr.Markdown(
        "# 🧾 LedgerLM\n"
        "A **Qwen2.5-1.5B model fine-tuned with QLoRA** to turn Mauritian invoices, receipts and bills "
        "(English/French, MUR/USD/EUR) into validated JSON. Served here with transformers on ZeroGPU; "
        "the Docker build runs the 4-bit GGUF on CPU via llama.cpp.  \n"
        "📱 **[Open the mobile scanner app](/app/)**: take a photo of a receipt on your phone.  \n"
        "API: `POST /extract` · docs at `/docs` · metrics at `/metrics`"
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Textbox(label="Document text", lines=18, placeholder="Paste receipt / invoice text…")
            upl = gr.File(label="…or upload a PDF / TXT", file_types=[".pdf", ".txt"])
            btn = gr.Button("Extract", variant="primary")
        with gr.Column():
            summary = gr.Markdown("*Your summary will appear here.*")
            items = gr.Dataframe(headers=ITEM_HEADERS, label="Items", interactive=False, wrap=True)
            details = gr.Dataframe(headers=DETAIL_HEADERS, label="Document details", interactive=False, wrap=True)
            with gr.Accordion("Raw JSON (what the API returns)", open=False):
                out = gr.JSON(label="Extracted JSON")
            info = gr.Markdown()
    if EXAMPLES:
        gr.Examples(examples=[[e] for e in EXAMPLES], inputs=[inp], label="Try an example")
    btn.click(ui_extract, inputs=[inp, upl], outputs=[summary, items, details, out, info])

# ssr_mode=False: on Spaces, Gradio SSR starts a Node.js server that grabs port 7860 first.
app = gr.mount_gradio_app(app, demo, path="/", ssr_mode=False)
