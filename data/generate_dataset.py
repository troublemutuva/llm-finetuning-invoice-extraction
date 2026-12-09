"""Generate a synthetic Mauritian financial-document dataset.

Every document is rendered as messy, OCR-like text (mixed English/French labels,
varied date and number formats, noisy headers/footers) together with the exact
JSON label it was rendered from, so labels are always correct.

All vendor names, BRNs, VAT numbers and phone numbers are fictional.

Usage:
    python data/generate_dataset.py --train 2000 --val 200 --test 200 --seed 42
Outputs data/processed/{train,val,test}.jsonl with fields: id, text, label, messages
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ledgerlm.prompts import build_messages  # noqa: E402
from ledgerlm.schema import Extraction  # noqa: E402

# (category) -> vendors, doc types, items [(description, low, high, qty_kind)]
CATALOG: dict[str, dict] = {
    "groceries": {
        "vendors": ["Bazar Central Supermarket", "Rose-Hill Family Store", "Mahebourg Mini Market", "Flacq Fresh Mart"],
        "doc_types": ["receipt"],
        "items": [("Basmati rice 5kg", 250, 450, "int"), ("Cooking oil 1L", 80, 140, "int"), ("Dholl 1kg", 60, 110, "int"),
                  ("Sugar 1kg", 35, 60, "int"), ("Milk powder 400g", 180, 260, "int"), ("Bread loaf", 15, 30, "int"),
                  ("Chicken 1kg", 180, 260, "int"), ("Tomatoes 1kg", 40, 120, "int"), ("Eggs x12", 90, 130, "int"),
                  ("Tea bags x100", 120, 190, "int")],
    },
    "restaurant": {
        "vendors": ["Grand Baie Bistro", "Le Morne Seafood Grill", "Port Louis Dim Sum House", "Quatre Bornes Curry Corner"],
        "doc_types": ["receipt"],
        "items": [("Chicken briyani", 250, 450, "int"), ("Mine frite", 150, 280, "int"), ("Dholl puri x2", 40, 80, "int"),
                  ("Fish vindaye", 300, 550, "int"), ("Local beer", 90, 150, "int"), ("Fresh juice", 90, 160, "int"),
                  ("Octopus curry", 350, 600, "int"), ("Gateau piment x10", 30, 60, "int")],
    },
    "fuel": {
        "vendors": ["Island Fuel Station Rose-Hill", "Coastal Petroleum Curepipe", "Northway Service Station"],
        "doc_types": ["receipt"],
        "items": [("Unleaded petrol (L)", 60, 75, "litres"), ("Diesel (L)", 55, 70, "litres"),
                  ("Engine oil 1L", 350, 650, "int"), ("Car wash", 200, 400, "one")],
    },
    "utilities": {
        "vendors": ["Island Power Co.", "Central Water Services"],
        "doc_types": ["utility_bill"],
        "items": [("Electricity consumption (kWh)", 5, 9, "kwh"), ("Fixed charge", 50, 150, "one"),
                  ("Water consumption (m3)", 10, 30, "m3"), ("Meter rental", 20, 60, "one")],
    },
    "telecom": {
        "vendors": ["Dodo Telecom Ltd", "IslandNet Fibre"],
        "doc_types": ["utility_bill", "invoice"],
        "items": [("Fibre 100Mbps monthly", 1200, 2500, "one"), ("Mobile postpaid plan", 500, 1500, "one"),
                  ("Data add-on 10GB", 200, 400, "int"), ("Router rental", 100, 200, "one")],
    },
    "hardware": {
        "vendors": ["Port Louis Hardware Ltd", "Vacoas Building Supplies"],
        "doc_types": ["invoice", "receipt"],
        "items": [("Cement bag 50kg", 280, 360, "int"), ("PVC pipe 3m", 150, 400, "int"), ("Paint 5L", 900, 1800, "int"),
                  ("Drill bits set", 400, 900, "int"), ("Nails 1kg", 80, 150, "int"), ("Electric cable 10m", 350, 700, "int")],
    },
    "pharmacy": {
        "vendors": ["Curepipe Pharmacie", "Pharmacie du Centre Moka"],
        "doc_types": ["receipt"],
        "items": [("Paracetamol 500mg x20", 40, 90, "int"), ("Vitamin C 1000mg", 250, 450, "int"),
                  ("Hand sanitiser 500ml", 120, 220, "int"), ("Plasters box", 60, 140, "int"), ("Cough syrup", 180, 320, "int")],
    },
    "electronics": {
        "vendors": ["Ebene Tech Store", "Cyber Island Electronics"],
        "doc_types": ["invoice", "receipt"],
        "items": [("Laptop 14in", 22000, 45000, "one"), ("Wireless mouse", 450, 1200, "int"),
                  ("USB-C charger 65W", 1200, 2500, "int"), ("Monitor 24in", 5500, 9500, "int"), ("HDMI cable 2m", 250, 600, "int")],
    },
    "travel": {
        "vendors": ["Paradise Coast Hotel", "Lagoon Car Rental", "Island Airways Travel"],
        "doc_types": ["invoice"],
        "items": [("Deluxe room night", 4500, 12000, "int"), ("Car rental per day", 1200, 2500, "int"),
                  ("Airport transfer", 1500, 3000, "one"), ("Flight MRU-RRG", 8000, 15000, "int")],
    },
    "professional_services": {
        "vendors": ["Moka Accounting Partners", "Ebene Legal Consultants", "DataBridge Analytics Ltd"],
        "doc_types": ["invoice"],
        "items": [("Consulting hours", 1500, 4000, "hours"), ("Monthly bookkeeping", 5000, 15000, "one"),
                  ("Tax filing service", 8000, 20000, "one"), ("Report preparation", 3000, 9000, "one")],
    },
}

TOWNS = ["Port Louis", "Curepipe", "Rose-Hill", "Quatre Bornes", "Vacoas", "Moka", "Ebene", "Grand Baie", "Mahebourg", "Flacq"]
STREETS = ["Royal Road", "St Jean Road", "Avenue des Flamboyants", "Rue La Paix", "Coastal Road", "Sir William Newton St"]
CUSTOMERS = ["A. Ramdin", "Sunrise Trading Ltd", "K. Appadoo", "Blue Lagoon Events", "M. Lebon", "Ocean Freight Co."]
FR_MONTHS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]
FX = {"MUR": 1.0, "USD": 1 / 46.0, "EUR": 1 / 50.0}

L = {
    "en": dict(invoice="TAX INVOICE", receipt="RECEIPT", bill="STATEMENT OF ACCOUNT", date="Date", no="Invoice No",
               rno="Receipt", bno="Bill No", sub="Subtotal", vat="VAT 15%", total="TOTAL", desc="Description",
               qty="Qty", price="Unit Price", amt="Amount", bill_to="Bill To", thanks="Thank you for your business!"),
    "fr": dict(invoice="FACTURE", receipt="TICKET DE CAISSE", bill="RELEVÉ DE COMPTE", date="Date", no="Facture N°",
               rno="Ticket", bno="Facture N°", sub="Sous-total", vat="TVA 15%", total="Total TTC", desc="Désignation",
               qty="Qté", price="P.U.", amt="Montant", bill_to="Client", thanks="Merci de votre visite"),
}


def fmt_date(d: date, rng: random.Random, lang: str) -> str:
    choice = rng.randint(0, 5)
    if lang == "fr" and choice == 5:
        return f"{d.day} {FR_MONTHS[d.month - 1]} {d.year}"
    return [
        d.strftime("%d/%m/%Y"), d.strftime("%d-%m-%Y"), d.strftime("%d %b %Y"),
        d.strftime("%Y-%m-%d"), d.strftime("%d.%m.%Y"), d.strftime("%d %B %Y"),
    ][choice]


def fmt_money(x: float, cur: str, rng: random.Random, symbol: bool = True) -> str:
    style = rng.randint(0, 3)
    if style == 3 and cur != "USD":  # European style 1.250,00
        num = f"{x:,.2f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    elif style == 2:
        num = f"{x:.2f}"
    else:
        num = f"{x:,.2f}"
    if not symbol:
        return num
    sym = {"MUR": rng.choice(["Rs ", "Rs", "MUR "]), "USD": rng.choice(["$", "USD "]), "EUR": rng.choice(["€", "EUR "])}[cur]
    return f"{sym}{num}" if rng.random() < 0.8 else f"{num} {sym.strip()}"


def noise(line: str, rng: random.Random) -> str:
    """OCR-style noise on decorative lines only (never on labelled values)."""
    swaps = {"o": "0", "l": "1", "e": "c", "S": "5", "B": "8"}
    out = []
    for ch in line:
        out.append(swaps[ch] if ch in swaps and rng.random() < 0.04 else ch)
    return "".join(out)


def make_doc(rng: random.Random) -> tuple[str, dict]:
    category = rng.choice(list(CATALOG))
    spec = CATALOG[category]
    vendor = rng.choice(spec["vendors"])
    doc_type = rng.choice(spec["doc_types"])
    lang = "fr" if rng.random() < 0.25 else "en"
    lab = L[lang]
    currency = "MUR"
    if category in ("travel", "professional_services") and rng.random() < 0.4:
        currency = rng.choice(["USD", "EUR"])

    d = date(2024, 1, 1) + timedelta(days=rng.randint(0, 1065))
    vat_registered = doc_type != "receipt" or rng.random() < 0.6
    brn = f"C{rng.randint(10**7, 10**8 - 1)}" if rng.random() < 0.8 else None
    vat_no = f"VAT{rng.randint(20000000, 27999999)}" if vat_registered else None
    prefix = {"invoice": "INV", "receipt": "R", "utility_bill": "BL"}[doc_type]
    doc_no = f"{prefix}-{d.year}-{rng.randint(1, 99999):05d}" if rng.random() < 0.9 else None

    items = []
    for desc, lo, hi, kind in rng.sample(spec["items"], k=rng.randint(1, min(5, len(spec["items"])))):
        unit = round(rng.uniform(lo, hi) * FX[currency], 2)
        qty = {"int": rng.randint(1, 6), "one": 1, "litres": round(rng.uniform(8, 50), 2),
               "kwh": rng.randint(100, 600), "m3": rng.randint(5, 40), "hours": rng.randint(2, 20)}[kind]
        items.append({"description": desc, "quantity": float(qty), "unit_price": unit, "amount": round(qty * unit, 2)})

    subtotal = round(sum(i["amount"] for i in items), 2)
    vat = round(subtotal * 0.15, 2) if vat_registered else 0.0
    total = round(subtotal + vat, 2)

    label = {
        "doc_type": doc_type, "vendor": vendor, "vendor_brn": brn, "vat_number": vat_no,
        "document_number": doc_no, "date": d.isoformat(), "currency": currency, "line_items": items,
        "subtotal": subtotal, "vat": vat, "total": total, "category": category,
    }
    Extraction.model_validate(label)  # every label must satisfy the schema

    town = rng.choice(TOWNS)
    header = [vendor.upper() if rng.random() < 0.5 else vendor,
              noise(f"{rng.randint(1, 120)} {rng.choice(STREETS)}, {town}", rng),
              noise(f"Tel: +230 {rng.randint(2000000, 5999999)}", rng)]
    if brn:
        header.append(f"BRN: {brn}")
    if vat_no:
        header.append(f"VAT Reg No: {vat_no}" if lang == "en" else f"N° TVA: {vat_no}")

    lines = header + [""]
    title = {"invoice": lab["invoice"], "receipt": lab["receipt"], "utility_bill": lab["bill"]}[doc_type]
    no_label = {"invoice": lab["no"], "receipt": lab["rno"], "utility_bill": lab["bno"]}[doc_type]
    lines.append(title)
    if doc_no:
        lines.append(f"{no_label}: {doc_no}")
    lines.append(f"{lab['date']}: {fmt_date(d, rng, lang)}")
    if doc_type == "invoice":
        lines.append(f"{lab['bill_to']}: {rng.choice(CUSTOMERS)}")
    if doc_type == "utility_bill":
        lines.append(f"Account: {rng.randint(1000000, 9999999)}")
    lines.append(f"Currency: {currency}" if rng.random() < 0.5 else "")
    lines.append("-" * rng.randint(24, 40))

    if doc_type == "receipt":
        for it in items:
            q = f"{it['quantity']:g}"
            lines.append(f"{q} x {it['description']} @ {fmt_money(it['unit_price'], currency, rng, False)}"
                         f"   {fmt_money(it['amount'], currency, rng, False)}")
    else:
        lines.append(f"{lab['desc']} | {lab['qty']} | {lab['price']} | {lab['amt']}")
        for it in items:
            lines.append(f"{it['description']} | {it['quantity']:g} | "
                         f"{fmt_money(it['unit_price'], currency, rng, False)} | "
                         f"{fmt_money(it['amount'], currency, rng, False)}")

    lines.append("-" * rng.randint(24, 40))
    lines.append(f"{lab['sub']}: {fmt_money(subtotal, currency, rng)}")
    if vat_registered:
        lines.append(f"{lab['vat']}: {fmt_money(vat, currency, rng)}")
    elif rng.random() < 0.5:
        lines.append("VAT: N/A" if lang == "en" else "TVA: non applicable")
    lines.append(f"{lab['total']}: {fmt_money(total, currency, rng)}")
    lines.append("")
    lines.append(noise(lab["thanks"], rng))
    if rng.random() < 0.3:
        lines.append(noise(rng.choice(["Goods sold are not returnable", "Paiement par carte accepté", "www.example.mu"]), rng))

    text = "\n".join(l for l in lines if l is not None)
    if rng.random() < 0.2:  # stray blank lines / spacing like real OCR
        text = text.replace("\n", "\n\n", rng.randint(1, 3))
    return text, label


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=2000)
    p.add_argument("--val", type=int, default=200)
    p.add_argument("--test", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    seen: set[str] = set()
    for split, n in (("train", a.train), ("val", a.val), ("test", a.test)):
        path = a.out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            i = 0
            while i < n:
                text, label = make_doc(rng)
                if text in seen:  # no leakage between splits
                    continue
                seen.add(text)
                row = {"id": f"{split}-{i:05d}", "text": text, "label": label,
                       "messages": build_messages(text, label)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                i += 1
        print(f"wrote {n:>5} rows -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
