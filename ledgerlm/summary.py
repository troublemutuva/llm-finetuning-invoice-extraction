"""Human-friendly views of an extraction: a plain-English summary and tables.

Used by the Gradio UI. The API still returns JSON (other programs rely on it).
"""

from __future__ import annotations

from datetime import date

CATEGORY_LABELS = {
    "groceries": ("🛒", "Groceries"),
    "restaurant": ("🍽️", "Restaurant"),
    "fuel": ("⛽", "Fuel"),
    "utilities": ("💡", "Utilities"),
    "telecom": ("📶", "Telecom"),
    "hardware": ("🔧", "Hardware"),
    "pharmacy": ("💊", "Pharmacy"),
    "electronics": ("💻", "Electronics"),
    "travel": ("✈️", "Travel"),
    "professional_services": ("💼", "Professional services"),
}
DOC_LABELS = {"invoice": "Invoice", "receipt": "Receipt", "utility_bill": "Utility bill"}
CURRENCY_SYMBOL = {"MUR": "Rs ", "USD": "$", "EUR": "€"}


def money(amount: float | int | None, currency: str = "MUR") -> str:
    return f"{CURRENCY_SYMBOL.get(currency, currency + ' ')}{float(amount or 0):,.2f}"


def nice_date(iso: str | None) -> str:
    try:
        d = date.fromisoformat(iso or "")
    except ValueError:
        return iso or "unknown date"
    return f"{d.day} {d.strftime('%b %Y')}"


def _qty(q: float | int) -> str:
    q = float(q)
    return f"{q:g}"


def summary_markdown(d: dict) -> str:
    """Plain-English summary card (Markdown)."""
    cur = d.get("currency", "MUR")
    emoji, label = CATEGORY_LABELS.get(d.get("category", ""), ("🧾", str(d.get("category", "Other"))))
    items = d.get("line_items") or []
    n = len(items)
    vat = float(d.get("vat") or 0)
    vat_txt = f"including **{money(vat, cur)} VAT**" if vat > 0 else "with **no VAT** charged"
    biggest = max(items, key=lambda it: float(it.get("amount") or 0), default=None)
    lines = [
        f"### {emoji} {d.get('vendor', 'Unknown vendor')}",
        f"**{DOC_LABELS.get(d.get('doc_type'), d.get('doc_type', 'Document'))}** · {nice_date(d.get('date'))}"
        + (f" · No. {d['document_number']}" if d.get("document_number") else ""),
        "",
        f"## {money(d.get('total'), cur)}",
        "",
        f"You spent **{money(d.get('total'), cur)}** at **{d.get('vendor', 'this vendor')}** on "
        f"**{nice_date(d.get('date'))}** ({label.lower()}): {n} item{'s' if n != 1 else ''}, {vat_txt}.",
    ]
    if biggest and n > 1:
        lines.append(
            f"Biggest item: **{biggest.get('description')}** at {money(biggest.get('amount'), cur)}."
        )
    return "\n".join(lines)


def items_table(d: dict) -> list[list]:
    """Rows for the line-items table: Item, Qty, Unit price, Amount."""
    cur = d.get("currency", "MUR")
    rows = [
        [it.get("description", ""), _qty(it.get("quantity", 0)), money(it.get("unit_price"), cur), money(it.get("amount"), cur)]
        for it in (d.get("line_items") or [])
    ]
    rows += [
        ["Subtotal", "", "", money(d.get("subtotal"), cur)],
        ["VAT", "", "", money(d.get("vat"), cur)],
        ["TOTAL", "", "", money(d.get("total"), cur)],
    ]
    return rows


def details_table(d: dict) -> list[list]:
    """Rows for the document-details table: Field, Value."""
    emoji, label = CATEGORY_LABELS.get(d.get("category", ""), ("🧾", str(d.get("category", ""))))
    return [
        ["Vendor", d.get("vendor") or "—"],
        ["Document type", DOC_LABELS.get(d.get("doc_type"), d.get("doc_type") or "—")],
        ["Document number", d.get("document_number") or "—"],
        ["Date", nice_date(d.get("date"))],
        ["Category", f"{emoji} {label}"],
        ["Currency", d.get("currency") or "—"],
        ["BRN", d.get("vendor_brn") or "—"],
        ["VAT registration", d.get("vat_number") or "—"],
    ]
