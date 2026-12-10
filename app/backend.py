"""Model backends.

- TransformersBackend: base Qwen2.5-1.5B-Instruct + the LedgerLM LoRA adapter, run with
                       Hugging Face transformers. Used on Hugging Face Spaces (ZeroGPU): no
                       compiling, and it runs on the GPU when ZeroGPU provides one.
- LlamaCppBackend:     the 4-bit GGUF on CPU via llama.cpp. Used in Docker / locally.
- FakeBackend:         deterministic stub for tests and CI (no model download).

Choose with LEDGERLM_BACKEND=auto|transformers|llamacpp|fake (default auto:
llama.cpp if it is installed, otherwise transformers).
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import threading
from dataclasses import dataclass

log = logging.getLogger("ledgerlm")

# ZeroGPU: functions decorated with spaces.GPU get a GPU for the duration of the call.
# On ZeroGPU the import MUST succeed (and happen before Gradio is mounted), so errors are not hidden.
ON_ZEROGPU = os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "true", "yes")
if ON_ZEROGPU:
    import spaces

    _gpu = spaces.GPU(duration=90)
else:

    def _gpu(fn):
        return fn


class ModelUnavailable(RuntimeError):
    """The model could not be downloaded or loaded."""


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int


class FakeBackend:
    name = "fake"
    loaded = True
    load_error = None

    def load(self) -> None:
        pass

    def generate(self, messages: list[dict], temperature: float = 0.0) -> Generation:
        out = {
            "doc_type": "receipt", "vendor": "Test Vendor", "vendor_brn": None, "vat_number": None,
            "document_number": "R-2026-00001", "date": "2026-12-08", "currency": "MUR",
            "line_items": [{"description": "Bread loaf", "quantity": 2, "unit_price": 25.0, "amount": 50.0}],
            "subtotal": 50.0, "vat": 0.0, "total": 50.0, "category": "groceries",
        }
        return Generation(json.dumps(out), prompt_tokens=100, completion_tokens=80)


# ---------------------------------------------------------------- transformers
_HF: dict = {}  # model + tokenizer, module-level so the ZeroGPU function can reach them


@_gpu
def _hf_generate(prompt: str, temperature: float, max_new_tokens: int) -> tuple[str, int, int]:
    import torch

    model, tok = _HF["model"], _HF["tokenizer"]
    # On ZeroGPU the model is loaded on CPU in the main process; a GPU exists only inside this
    # function, so move it here (once per GPU worker).
    if torch.cuda.is_available() and model.device.type != "cuda":
        model.to("cuda")
    enc = tok(prompt, return_tensors="pt").to(model.device)
    kwargs = {"max_new_tokens": max_new_tokens, "pad_token_id": tok.pad_token_id or tok.eos_token_id}
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        kwargs.update(do_sample=False)
    with torch.inference_mode():
        out = model.generate(**enc, **kwargs)
    n_in = enc["input_ids"].shape[1]
    new = out[0, n_in:]
    return tok.decode(new, skip_special_tokens=True), int(n_in), int(new.shape[0])


class TransformersBackend:
    name = "transformers"

    def __init__(self) -> None:
        self.base_model = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
        self.adapter = os.getenv("ADAPTER_REPO", "TroubleMutuva/ledgerlm-qwen2.5-1.5b-lora")
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "768"))
        self._lock = threading.Lock()
        self.load_error: str | None = None

    @property
    def loaded(self) -> bool:
        return "model" in _HF

    def load(self) -> None:
        with self._lock:
            if self.loaded:
                return
            try:
                import torch
                from peft import PeftModel
                from transformers import AutoModelForCausalLM, AutoTokenizer

                # ZeroGPU: never touch CUDA in the main process; load bf16 on CPU, the GPU
                # function moves it. Plain GPU machine: load straight onto the GPU.
                local_cuda = (not ON_ZEROGPU) and torch.cuda.is_available()
                dtype = torch.bfloat16 if (ON_ZEROGPU or local_cuda) else torch.float32
                log.info("loading tokenizer + base model %s (%s)", self.base_model, dtype)
                # On ZeroGPU, torch reports CUDA as available in the main process, but real CUDA
                # calls fail there. Pin every load step to the CPU so nothing touches CUDA.
                tok = AutoTokenizer.from_pretrained(self.base_model)
                model = AutoModelForCausalLM.from_pretrained(self.base_model, dtype=dtype, device_map="cpu")
                if self.adapter:
                    # LoRA trained on the 4-bit base applies to the full-precision base too;
                    # merging removes the adapter overhead at inference time.
                    log.info("applying LoRA adapter %s", self.adapter)
                    model = PeftModel.from_pretrained(model, self.adapter, torch_device="cpu").merge_and_unload()
                model.eval()
                if local_cuda:
                    model.to("cuda")
                _HF.update(model=model, tokenizer=tok)
                self.load_error = None
                log.info("model ready (zerogpu=%s)", ON_ZEROGPU)
            except Exception as e:  # surfaced via /health and a 503, not a crash
                self.load_error = f"{type(e).__name__}: {e}"
                raise ModelUnavailable(
                    f"Could not load {self.base_model} + {self.adapter}: {self.load_error}"
                ) from e

    def generate(self, messages: list[dict], temperature: float = 0.0) -> Generation:
        self.load()
        prompt = _HF["tokenizer"].apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        text, n_in, n_out = _hf_generate(prompt, temperature, self.max_new_tokens)
        return Generation(text=text, prompt_tokens=n_in, completion_tokens=n_out)


# ---------------------------------------------------------------- llama.cpp
class LlamaCppBackend:
    name = "llamacpp"

    def __init__(self) -> None:
        self.repo_id = os.getenv("MODEL_REPO", "TroubleMutuva/ledgerlm-qwen2.5-1.5b-GGUF")
        self.filename = os.getenv("MODEL_FILE", "*Q4_K_M.gguf")
        self.n_ctx = int(os.getenv("N_CTX", "4096"))
        self.n_threads = int(os.getenv("N_THREADS", str(os.cpu_count() or 2)))
        self._llm = None
        self._lock = threading.Lock()
        self.load_error: str | None = None

    @property
    def loaded(self) -> bool:
        return self._llm is not None

    def load(self) -> None:
        with self._lock:
            if self._llm is None:
                from llama_cpp import Llama  # imported lazily so CI does not need it

                try:
                    self._llm = Llama.from_pretrained(
                        repo_id=self.repo_id,
                        filename=self.filename,
                        n_ctx=self.n_ctx,
                        n_threads=self.n_threads,
                        verbose=False,
                    )
                    self.load_error = None
                except Exception as e:  # surfaced via /health and a 503, not a crash
                    self.load_error = f"{type(e).__name__}: {e}"
                    raise ModelUnavailable(
                        f"Could not load {self.repo_id}/{self.filename}: {self.load_error}"
                    ) from e

    def generate(self, messages: list[dict], temperature: float = 0.0) -> Generation:
        self.load()
        with self._lock:  # llama.cpp context is not thread-safe
            res = self._llm.create_chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=1024,
                # Grammar-constrained decoding: output is always syntactically valid JSON.
                response_format={"type": "json_object"},
            )
        usage = res.get("usage", {})
        return Generation(
            text=res["choices"][0]["message"]["content"],
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )


def get_backend():
    kind = os.getenv("LEDGERLM_BACKEND", "auto").lower()
    if kind == "fake":
        return FakeBackend()
    if kind == "transformers":
        return TransformersBackend()
    if kind == "llamacpp":
        return LlamaCppBackend()
    return LlamaCppBackend() if importlib.util.find_spec("llama_cpp") else TransformersBackend()
