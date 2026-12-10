"""Evaluation metrics for structured extraction.

Reported metrics:
- json_valid_rate:    output parses as a JSON object
- schema_valid_rate:  output also passes the pydantic schema (incl. totals check)
- field_accuracy:     mean exact-match over scalar fields (numbers within 0.01)
- line_item_f1:       F1 over line items matched on (description, amount)
- total_exact_rate:   total amount correct (the field finance teams care about most)
- doc_exact_rate:     every scalar field AND every line item correct
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from typing import Any

from pydantic import ValidationError

from ledgerlm.schema import Extraction

SCALAR_FIELDS = [
    "doc_type",
    "vendor",
    "vendor_brn",
    "vat_number",
    "document_number",
    "date",
    "currency",
    "subtotal",
    "vat",
    "total",
    "category",
]

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json(text: str) -> dict | None:
    """Best-effort parse of model output into a dict (strips code fences / chatter)."""
    if not text:
        return None
    cleaned = _FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _norm(v: Any) -> Any:
    # Hugging Face `datasets` parses ISO date strings into datetime objects; compare as YYYY-MM-DD.
    if isinstance(v, (_dt.date, _dt.datetime)):
        return v.isoformat()[:10]
    if isinstance(v, str):
        return " ".join(v.casefold().split())
    return v


def field_match(pred: Any, gold: Any) -> bool:
    if gold is None or pred is None:
        return gold is None and pred is None
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        try:
            return abs(float(pred) - float(gold)) <= 0.01
        except (TypeError, ValueError):
            return False
    return _norm(pred) == _norm(gold)


def line_item_prf(pred_items: list, gold_items: list) -> tuple[float, float, float]:
    """Greedy matching on (normalised description, amount)."""
    pred_items = [p for p in (pred_items or []) if isinstance(p, dict)]
    gold_items = gold_items or []
    if not pred_items and not gold_items:
        return 1.0, 1.0, 1.0
    used = set()
    tp = 0
    for g in gold_items:
        for i, p in enumerate(pred_items):
            if i in used:
                continue
            if field_match(p.get("description"), g["description"]) and field_match(
                p.get("amount"), g["amount"]
            ):
                used.add(i)
                tp += 1
                break
    precision = tp / len(pred_items) if pred_items else 0.0
    recall = tp / len(gold_items) if gold_items else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate(predictions: list[str], golds: list[dict]) -> dict:
    """Compare raw model outputs (strings) against gold label dicts."""
    assert len(predictions) == len(golds), "predictions and golds differ in length"
    n = len(golds)
    per_field = {f: 0 for f in SCALAR_FIELDS}
    json_ok = schema_ok = total_ok = doc_ok = 0
    li_f1_sum = 0.0

    for raw, gold in zip(predictions, golds, strict=True):
        pred = parse_json(raw)
        if pred is None:
            continue
        json_ok += 1
        try:
            Extraction.model_validate(pred)
            schema_ok += 1
        except ValidationError:
            pass
        all_fields = True
        for f in SCALAR_FIELDS:
            ok = field_match(pred.get(f), gold.get(f))
            per_field[f] += ok
            all_fields &= ok
        total_ok += field_match(pred.get("total"), gold.get("total"))
        _, _, f1 = line_item_prf(pred.get("line_items"), gold.get("line_items"))
        li_f1_sum += f1
        doc_ok += all_fields and f1 == 1.0

    per_field_acc = {f: round(c / n, 4) for f, c in per_field.items()}
    return {
        "n": n,
        "json_valid_rate": round(json_ok / n, 4),
        "schema_valid_rate": round(schema_ok / n, 4),
        "field_accuracy": round(sum(per_field_acc.values()) / len(SCALAR_FIELDS), 4),
        "line_item_f1": round(li_f1_sum / n, 4),
        "total_exact_rate": round(total_ok / n, 4),
        "doc_exact_rate": round(doc_ok / n, 4),
        "per_field": per_field_acc,
    }
