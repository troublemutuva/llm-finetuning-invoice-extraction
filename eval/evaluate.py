"""Live evaluation against a running LedgerLM API (local Docker or the HF Space).

    python eval/evaluate.py --api-url https://troublemutuva-ledgerlm.hf.space --n 20 --min-field-acc 0.85

Exits with code 1 if field accuracy is below the threshold (usable as a deploy gate).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ledgerlm.metrics import evaluate  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--api-url", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--min-field-acc", type=float, default=0.0)
    p.add_argument("--timeout", type=float, default=180)
    a = p.parse_args()

    path = ROOT / "data" / "processed" / f"{a.split}.jsonl"
    rows = [json.loads(line) for line in path.open()][: a.n]
    preds, latencies = [], []
    with httpx.Client(base_url=a.api_url.rstrip("/"), timeout=a.timeout) as client:
        for i, row in enumerate(rows, 1):
            t0 = time.perf_counter()
            r = client.post("/extract", json={"text": row["text"]})
            latencies.append(time.perf_counter() - t0)
            preds.append(json.dumps(r.json()["data"]) if r.status_code == 200 else "")
            print(f"{i}/{len(rows)} status={r.status_code} {latencies[-1]:.1f}s", flush=True)

    m = evaluate(preds, [r["label"] for r in rows])
    m["mean_latency_s"] = round(sum(latencies) / len(latencies), 2)
    print(json.dumps(m, indent=2))
    if m["field_accuracy"] < a.min_field_acc:
        print(f"EVAL GATE FAILED: field_accuracy {m['field_accuracy']} < {a.min_field_acc}")
        sys.exit(1)
    print("EVAL GATE PASSED")


if __name__ == "__main__":
    main()
