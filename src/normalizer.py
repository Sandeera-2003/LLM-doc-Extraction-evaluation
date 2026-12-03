"""Approved formatting normalization applied to BOTH expected and predicted values.

Approved changes (do not change meaning):
  * null-like tokens ("null", "N/A", "") -> None
  * money: currency codes/symbols stripped, thousands separators removed,
    compared with Decimal ("11,300.00" == "11300.00" == "11300")
  * dates: unambiguous written formats converted to YYYY-MM-DD
    (numeric DD/MM vs MM/DD is NOT guessed)
  * currency: trimmed + upper-cased
  * names: case-insensitive, whitespace/trailing punctuation collapsed
  * invoice number: surrounding whitespace only (case, zeros, punctuation preserved)
Everything else must match exactly.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

from .schema import DATE_FIELDS, MONEY_FIELDS

NULL_TOKENS = {"", "null", "none", "n/a", "nan"}

_CURRENCY_WORDS = re.compile(r"\b(?:rs|lkr|usd|eur|gbp|inr|aud|cad|sgd)\b\.?", re.I)
_CURRENCY_SYMBOLS = re.compile(r"[$€£¥₹]")


def _is_null(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in NULL_TOKENS)


def parse_money(text: str) -> Optional[Decimal]:
    """Parse a printed amount into a Decimal, or None if it is not a clean number."""
    t = _CURRENCY_WORDS.sub("", text)
    t = _CURRENCY_SYMBOLS.sub("", t)
    t = re.sub(r"[\s' ]", "", t)
    negative = False
    if t.startswith("(") and t.endswith(")"):
        negative, t = True, t[1:-1]
    if t.startswith("-"):
        negative, t = True, t[1:]
    if not t or not re.fullmatch(r"[\d.,]+", t):
        return None
    has_dot, has_comma = "." in t, "," in t
    if has_dot and has_comma:
        decimal_sep = "." if t.rfind(".") > t.rfind(",") else ","
        thousands = "," if decimal_sep == "." else "."
        t = t.replace(thousands, "").replace(decimal_sep, ".")
    elif has_comma:
        if re.fullmatch(r"\d{1,3}(,\d{3})+", t):
            t = t.replace(",", "")
        elif t.count(",") == 1:
            t = t.replace(",", ".")
        else:
            return None
    elif has_dot:
        if t.count(".") > 1:
            if re.fullmatch(r"\d{1,3}(\.\d{3})+", t):
                t = t.replace(".", "")
            else:
                return None
    try:
        d = Decimal(t)
    except InvalidOperation:
        return None
    return -d if negative else d


def _money_str(d: Decimal) -> str:
    if d.as_tuple().exponent >= -2:  # type: ignore[operator]
        d = d.quantize(Decimal("0.01"))
    return format(d, "f")


_DATE_FORMATS = ["%Y-%m-%d", "%Y.%m.%d", "%Y/%m/%d", "%d %B %Y", "%d %b %Y", "%B %d, %Y",
                 "%b %d, %Y", "%B %d %Y", "%b %d %Y", "%d-%b-%Y", "%d-%b-%y", "%d %B, %Y"]


def parse_date(text: str) -> Optional[date]:
    t = re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", text.strip(), flags=re.I)
    t = re.sub(r"\s+", " ", t)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(t, fmt).date()
        except ValueError:
            continue
    return None


def _clean_name(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r"\s+", " ", t).strip().casefold()
    return t.rstrip(".,;:")


def normalize(field: str, value: Any) -> Optional[str]:
    """Canonical comparison form of a field value; None means null."""
    if _is_null(value):
        return None
    text = str(value).strip()
    if field in MONEY_FIELDS:
        d = parse_money(text)
        return _money_str(d) if d is not None else text
    if field in DATE_FIELDS:
        d = parse_date(text)
        return d.isoformat() if d else text
    if field == "currency":
        return text.upper()
    if field == "invoice_number":
        return text
    return _clean_name(text)
