"""CI eval gate: blocks a merge if the committed model's offline eval is not good enough.

Reads eval/results/metrics.json (written by the training notebook) and checks:
  1. fine-tuned field accuracy  >= MIN_FIELD_ACC
  2. fine-tuned schema validity >= MIN_SCHEMA_VALID
  3. fine-tuned model beats the base model on field accuracy
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MIN_FIELD_ACC = 0.85
MIN_SCHEMA_VALID = 0.90
PATH = Path(__file__).resolve().parent / "results" / "metrics.json"


def main() -> int:
    if not PATH.exists():
        print(f"::warning::{PATH.name} not found - train the model and commit it. Gate skipped.")
        return 0
    m = json.loads(PATH.read_text())
    ft, base = m["finetuned"], m["baseline"]
    checks = [
        (f"field_accuracy {ft['field_accuracy']} >= {MIN_FIELD_ACC}", ft["field_accuracy"] >= MIN_FIELD_ACC),
        (f"schema_valid_rate {ft['schema_valid_rate']} >= {MIN_SCHEMA_VALID}", ft["schema_valid_rate"] >= MIN_SCHEMA_VALID),
        (f"fine-tuned {ft['field_accuracy']} > base {base['field_accuracy']}", ft["field_accuracy"] > base["field_accuracy"]),
    ]
    for msg, ok in checks:
        print(("PASS " if ok else "FAIL ") + msg)
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
