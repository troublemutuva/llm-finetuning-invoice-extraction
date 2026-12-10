from ledgerlm.summary import details_table, items_table, money, nice_date, summary_markdown

D = {
    "doc_type": "receipt", "vendor": "Vacoas Building Supplies", "vendor_brn": None, "vat_number": None,
    "document_number": "R-2024-31915", "date": "2024-04-10", "currency": "MUR",
    "line_items": [
        {"description": "Nails 1kg", "quantity": 1.0, "unit_price": 88.76, "amount": 88.76},
        {"description": "PVC pipe 3m", "quantity": 6.0, "unit_price": 244.6, "amount": 1467.6},
        {"description": "Electric cable 10m", "quantity": 3.0, "unit_price": 543.34, "amount": 1630.02},
    ],
    "subtotal": 3186.38, "vat": 0.0, "total": 3186.38, "category": "hardware",
}


def test_money_and_date():
    assert money(3186.38) == "Rs 3,186.38"
    assert money(1345.5, "USD") == "$1,345.50"
    assert nice_date("2024-04-10") == "10 Apr 2024"


def test_summary_sentence():
    s = summary_markdown(D)
    assert "Rs 3,186.38" in s and "Vacoas Building Supplies" in s
    assert "3 items" in s and "no VAT" in s and "Electric cable 10m" in s


def test_items_table_has_items_and_totals():
    rows = items_table(D)
    assert rows[0] == ["Nails 1kg", "1", "Rs 88.76", "Rs 88.76"]
    assert rows[-1] == ["TOTAL", "", "", "Rs 3,186.38"]
    assert len(rows) == 3 + 3


def test_details_table_dashes_for_missing():
    rows = dict(details_table(D))
    assert rows["BRN"] == "—" and rows["Category"].endswith("Hardware")
