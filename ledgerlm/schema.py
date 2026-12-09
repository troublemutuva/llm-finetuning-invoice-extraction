"""Pydantic schema the model output must satisfy before the API returns it."""

from __future__ import annotations

from datetime import date as _date
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from ledgerlm.prompts import CATEGORIES

Category = Literal[tuple(CATEGORIES)]  # type: ignore[valid-type]


class LineItem(BaseModel):
    description: str
    quantity: float
    unit_price: float
    amount: float


class Extraction(BaseModel):
    doc_type: Literal["invoice", "receipt", "utility_bill"]
    vendor: str = Field(min_length=1)
    vendor_brn: Optional[str] = None
    vat_number: Optional[str] = None
    document_number: Optional[str] = None
    date: str
    currency: Literal["MUR", "USD", "EUR"]
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: float
    vat: float
    total: float
    category: Category

    @field_validator("date")
    @classmethod
    def _iso_date(cls, v: str) -> str:
        _date.fromisoformat(v)  # raises ValueError if not YYYY-MM-DD
        return v

    @model_validator(mode="after")
    def _totals_add_up(self) -> "Extraction":
        # Business rule: subtotal + VAT must equal total (1 cent tolerance per side).
        if abs(self.subtotal + self.vat - self.total) > 0.02:
            raise ValueError(
                f"subtotal ({self.subtotal}) + vat ({self.vat}) != total ({self.total})"
            )
        return self
