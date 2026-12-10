---
title: LedgerLM
emoji: 🧾
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: space_app.py
python_version: "3.11"
pinned: false
short_description: Fine-tuned 1.5B LLM for invoice & receipt extraction
---

# 🧾 LedgerLM: a fine-tuned small LLM for financial document extraction

LedgerLM turns messy Mauritian invoices, receipts and utility bills (English/French; MUR, USD and EUR) into **validated JSON**: vendor, BRN, VAT number, date, line items, subtotal, VAT, total and spending category.

The model is **Qwen2.5-1.5B-Instruct fine-tuned with QLoRA** (Unsloth), exported to a **4-bit GGUF**, and served on **CPU** with llama.cpp behind FastAPI. The project covers the full LLMOps loop: data → baseline → fine-tune → eval → package → deploy → monitor → gate.

```
 synthetic data ──► QLoRA fine-tune (Colab T4) ──► eval vs base model ──► GGUF Q4_K_M ──► HF Hub
                                                        │                                  │
                                              metrics.json (CI gate)        Docker: FastAPI + Gradio + llama.cpp
                                                                                    │
                                                         /extract · /health · /metrics (Prometheus) · UI
```

## Results

| Metric (60 held-out docs) | Base Qwen2.5-1.5B | LedgerLM (fine-tuned) |
|---|---|---|
| JSON valid rate | _fill from notebook_ | |
| Schema valid rate (incl. subtotal + VAT = total) | | |
| Field accuracy | | |
| Line-item F1 | | |
| Total amount exact | | |
| Whole document exact | | |

_Numbers come from `eval/results/metrics.json`, which the training notebook writes._

## Features
- **Fine-tuning:** QLoRA (r=16, all attention + MLP projections), loss computed on the JSON answer only
- **Dataset:** 2,400 synthetic Mauritian documents with OCR noise, mixed EN/FR labels, and varied date and number formats; labels are exact by construction and there is no leakage between splits
- **Reliability:** grammar-constrained JSON decoding, a Pydantic schema plus a business rule (subtotal + VAT = total), and one self-correction retry that shows the model its validation error
- **Serving:** FastAPI + Gradio UI (paste text or upload a PDF), runs on a free 2-vCPU Hugging Face Space
- **Observability:** Prometheus metrics for latency, token counts, retries and failures
- **CI/CD:** ruff, pytest (13 tests), Docker build + container smoke test, an **eval gate** that blocks merges if model metrics regress, and auto-deploy to Hugging Face Spaces

## 📱 Mobile scanner app (LedgerLM Scan)

A phone-first web app: **take a photo of a receipt → text is read on the phone → LedgerLM extracts it → you get a spending summary.**

- **Camera capture** opens the phone's back camera; you can also upload from the gallery or paste text
- **On-device OCR** with Tesseract.js, plus image clean-up (greyscale, contrast) before reading. The photo never leaves the phone; only the text is sent
- **Editable text** so you can fix OCR mistakes before extracting
- **Summary card**: "You spent Rs 1,104.00 at Grand Baie Bistro on 8 Dec 2026: restaurant, 2 items, including Rs 144.00 VAT"
- **History + monthly totals by category**, stored only on the phone
- **Installable** (PWA): *Add to Home Screen* makes it open like a native app
- Wakes a sleeping free server automatically and shows progress while it does

**Links**
- Served by the API: `https://troublemutuva-ledgerlm.hf.space/app/`
- GitHub Pages: `https://troublemutuva.github.io/llm-finetuning-invoice-extraction/` (calls the Space API, which allows cross-origin requests)

```
📱 camera → Tesseract.js (on phone) → POST /extract → fine-tuned Qwen2.5-1.5B → validated JSON → summary + history
```

## Repo layout
```
ledgerlm/      prompts.py (one prompt for training and serving) · schema.py · metrics.py
data/          generate_dataset.py
notebooks/     finetune_qlora.ipynb (Colab/Kaggle T4)
app/           main.py (FastAPI + Gradio) · backend.py (llama.cpp / fake)
web/           mobile scanner PWA (index.html, app.js, styles.css, sw.js)
eval/          evaluate.py (live API eval) · check_gate.py (CI gate) · results/metrics.json
tests/         unit + API tests
Dockerfile     .github/workflows/{ci.yml, eval-live.yml, pages.yml}
```

---

## 🚀 Deploy today (about 1.5–2 hours, mostly waiting)

### 1. Push to GitHub (5 min)
```bash
cd ledgerlm
git init && git add . && git commit -m "LedgerLM: QLoRA fine-tuned LLM for financial document extraction"
git branch -M main
git remote add origin https://github.com/troublemutuva/llm-finetuning-invoice-extraction.git   # create the empty repo first
git push -u origin main
```

### 2. Fine-tune on a free GPU (45–60 min)
1. Create a Hugging Face **write** token: huggingface.co → Settings → Access Tokens.
2. Open `notebooks/finetune_qlora.ipynb` in **Google Colab** (File → Open notebook → GitHub tab) and select a **T4 GPU** runtime.
3. Add the secret `HF_TOKEN` (🔑 icon), check `HF_USERNAME` and `REPO_URL` in the config cell, then **Run all**.
4. When it finishes you'll have:
   - `troublemutuva/ledgerlm-qwen2.5-1.5b-GGUF` (the model the API serves)
   - `troublemutuva/ledgerlm-qwen2.5-1.5b-lora` (the adapter)
   - `metrics.json` (downloaded). Put it in `eval/results/`, fill in the Results table above, then commit and push.

### 3. Create the Hugging Face Space (5 min)
huggingface.co → New → Space → name `ledgerlm` → SDK **Gradio** → Blank → hardware **CPU basic (free)**.
In the Space's Settings → Variables: none needed (defaults point to `TroubleMutuva/ledgerlm-qwen2.5-1.5b-lora`).

### 4. Connect GitHub to the Space so every push deploys (5 min)
In the GitHub repo → Settings → Secrets and variables → Actions:
- **Secret** `HF_TOKEN` = your Hugging Face write token
- **Variable** `HF_SPACE` = `troublemutuva/ledgerlm`

Push any commit to `main`. CI runs tests → Docker build → deploy. The Space then installs the requirements (the first build compiles llama.cpp and takes about 10–15 min) and comes up at
**https://troublemutuva-ledgerlm.hf.space**

_No CI? You can push directly instead:_ `git push --force https://user:$HF_TOKEN@huggingface.co/spaces/troublemutuva/ledgerlm main`

### 5. Verify (5 min)
```bash
curl https://troublemutuva-ledgerlm.hf.space/health          # wait for "model_loaded": true
curl -X POST https://troublemutuva-ledgerlm.hf.space/extract \
  -H 'content-type: application/json' \
  -d '{"text":"GRAND BAIE BISTRO\nRECEIPT\nDate: 08/12/2026\n2 x Fish vindaye @ 420.00   840.00\nSubtotal: Rs 840.00\nVAT 15%: Rs 126.00\nTOTAL: Rs 966.00"}'
```
Then in GitHub → Actions → **Live eval (deployed Space)** → Run workflow, which scores the live API on 20 test docs.

## Run locally
```bash
docker build -t ledgerlm .
docker run -p 7860:7860 -e MODEL_REPO=troublemutuva/ledgerlm-qwen2.5-1.5b-GGUF ledgerlm
# without a model (UI/API dev):   docker run -p 7860:7860 -e LEDGERLM_BACKEND=fake ledgerlm
```
Tests: `pip install -r requirements.txt -r requirements-dev.txt && LEDGERLM_BACKEND=fake pytest -q`

## Configuration
| Env var | Default | Purpose |
|---|---|---|
| `LEDGERLM_BACKEND` | `auto` (Space: `transformers`, Docker: `llamacpp`) | `transformers`, `llamacpp` or `fake` (tests/CI) |
| `BASE_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | Base model for the transformers backend |
| `ADAPTER_REPO` | `TroubleMutuva/ledgerlm-qwen2.5-1.5b-lora` | Fine-tuned LoRA adapter (merged at load time) |
| `MODEL_REPO` / `MODEL_FILE` | `TroubleMutuva/ledgerlm-qwen2.5-1.5b-GGUF` / `*Q4_K_M.gguf` | GGUF for the llama.cpp backend |
| `CORS_ORIGINS` | `*` | Origins allowed to call the API from a browser |

**Two serving paths, one API:**
- **Hugging Face Space (ZeroGPU):** `transformers` + LoRA adapter on the GPU. No compiling, so builds take a few minutes.
- **Docker / AWS / local:** 4-bit GGUF on CPU via `llama.cpp`, with grammar-constrained JSON.

## Limitations and next steps
- The input is text: scanned images need OCR first (e.g. Tesseract or PaddleOCR in front of `/extract`).
- Training data is synthetic. The next step is to add about 200 hand-labelled real receipts and public sets (SROIE, CORD) and report per-source accuracy.
- A free CPU Space takes roughly 15–40 s per document. A GPU or a smaller 0.5B variant would be faster.
- Compare against a large API model on accuracy **and** cost per 1,000 documents.

_All vendors, BRNs, VAT numbers and phone numbers in the dataset are fictional._
