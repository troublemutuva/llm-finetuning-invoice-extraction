"""Single source of truth for the prompt used in training AND serving.

If the prompt at inference differs from the prompt at training, accuracy drops,
so both the dataset generator and the API import from here.
"""

from __future__ import annotations

import json

CATEGORIES = [
    "groceries",
    "restaurant",
    "fuel",
    "utilities",
    "telecom",
    "hardware",
    "pharmacy",
    "electronics",
    "travel",
    "professional_services",
]

SYSTEM_PROMPT = (
    "You are LedgerLM, a financial document extraction model. Read the document text "
    "and return ONLY a JSON object with exactly these keys:\n"
    'doc_type ("invoice" | "receipt" | "utility_bill"), vendor (string), '
    "vendor_brn (string or null), vat_number (string or null), document_number (string or null), "
    'date ("YYYY-MM-DD"), currency ("MUR" | "USD" | "EUR"), '
    "line_items (list of {description, quantity, unit_price, amount}), "
    "subtotal (number), vat (number), total (number), "
    f"category (one of: {', '.join(CATEGORIES)}).\n"
    "Write numbers without currency symbols or thousands separators. "
    "Use null when a field is not present. Never invent values."
)


def build_messages(document_text: str, answer: dict | None = None) -> list[dict]:
    """Chat messages for one document. Pass `answer` to build a training example."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": document_text.strip()},
    ]
    if answer is not None:
        messages.append(
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}
        )
    return messages
