"""Required output structure: the ten invoice fields."""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

FIELDS = [
    "invoice_number",
    "supplier_name",
    "customer_name",
    "invoice_date",
    "due_date",
    "currency",
    "subtotal",
    "tax_amount",
    "discount_amount",
    "total_amount",
]

DATE_FIELDS = {"invoice_date", "due_date"}
MONEY_FIELDS = {"subtotal", "tax_amount", "discount_amount", "total_amount"}


class InvoiceExtraction(BaseModel):
    """Every key is required (no defaults); a value may be null."""

    model_config = ConfigDict(extra="ignore")

    invoice_number: Optional[str]
    supplier_name: Optional[str]
    customer_name: Optional[str]
    invoice_date: Optional[str]
    due_date: Optional[str]
    currency: Optional[str]
    subtotal: Optional[str]
    tax_amount: Optional[str]
    discount_amount: Optional[str]
    total_amount: Optional[str]

    @field_validator("*", mode="before")
    @classmethod
    def _scalar_to_str(cls, v: Any) -> Any:
        if v is None or isinstance(v, str):
            return v
        if isinstance(v, bool):
            raise ValueError("boolean is not a valid field value")
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            return format(Decimal(repr(v)), "f")
        raise ValueError(f"unsupported value type: {type(v).__name__}")


def validate_prediction(obj: Any) -> tuple[Optional[dict], bool, list[str]]:
    """Return (prediction_dict, schema_valid, errors).

    prediction_dict keeps whichever FIELDS were present (missing keys are absent),
    so a structurally invalid answer can still be scored field by field.
    It is None only when the response is not a JSON object at all.
    """
    if not isinstance(obj, dict):
        return None, False, ["response is not a JSON object"]
    try:
        model = InvoiceExtraction.model_validate(obj)
        return model.model_dump(), True, []
    except ValidationError as exc:
        errs = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
        clean: dict = {}
        for k in FIELDS:
            if k in obj:
                v = obj[k]
                scalar = isinstance(v, (str, int, float)) and not isinstance(v, bool)
                clean[k] = str(v) if scalar else None
        return clean, False, errs
