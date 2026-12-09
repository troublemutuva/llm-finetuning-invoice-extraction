"""Model backends.

- LlamaCppBackend: loads the fine-tuned GGUF from the Hugging Face Hub and runs on CPU.
- FakeBackend:     deterministic stub used by tests and CI (no model download).

Choose with env LEDGERLM_BACKEND=llamacpp|fake (default llamacpp).
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass


class ModelUnavailable(RuntimeError):
    """The GGUF could not be downloaded or loaded."""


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


class LlamaCppBackend:
    name = "llamacpp"

    def __init__(self) -> None:
        self.repo_id = os.getenv("MODEL_REPO", "troublemutuva/ledgerlm-qwen2.5-1.5b-GGUF")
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
    kind = os.getenv("LEDGERLM_BACKEND", "llamacpp").lower()
    return FakeBackend() if kind == "fake" else LlamaCppBackend()
