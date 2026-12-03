import pytest

from src.normalizer import normalize, parse_money


@pytest.mark.parametrize("raw,expected", [
    ("11,300.00", "11300.00"), ("11300", "11300.00"), ("LKR 11,300.00", "11300.00"),
    ("1.234,50", "1234.50"), ("1,23,456.00", "123456.00"), ("$ 99.5", "99.50"),
    ("Rs. 12,500.00", "12500.00"), (11300.0, "11300.00"), ("12,50", "12.50"),
])
def test_money_formats_match(raw, expected):
    assert normalize("total_amount", raw) == expected


def test_money_difference_is_not_hidden():
    assert normalize("total_amount", "11300.00") != normalize("total_amount", "11800.00")
    assert normalize("total_amount", "11300.004") != normalize("total_amount", "11300.00")  # no rounding away errors


def test_money_garbage_kept_raw():
    assert normalize("subtotal", "about ten") == "about ten"
    assert parse_money("abc") is None


@pytest.mark.parametrize("raw", [None, "", "  ", "null", "N/A", "None"])
def test_null_like(raw):
    assert normalize("due_date", raw) is None


@pytest.mark.parametrize("raw,expected", [
    ("2026-11-01", "2026-11-01"), ("1st November 2026", "2026-11-01"), ("Nov 1, 2026", "2026-11-01"),
    ("01-Nov-26", "2026-11-01"), ("2026.11.01", "2026-11-01"), ("01 Nov 2026", "2026-11-01"),
])
def test_dates(raw, expected):
    assert normalize("invoice_date", raw) == expected


def test_ambiguous_numeric_date_not_guessed():
    assert normalize("invoice_date", "03/04/2026") == "03/04/2026"
    assert normalize("invoice_date", "03/04/2026") != "2026-04-03"


def test_invoice_number_preserved():
    assert normalize("invoice_number", " 000123 ") == "000123"
    assert normalize("invoice_number", "000123") != normalize("invoice_number", "123")
    assert normalize("invoice_number", "INV-001") != normalize("invoice_number", "inv-001")
    assert normalize("invoice_number", "INV-001") != normalize("invoice_number", "INV001")


def test_names_and_currency():
    assert normalize("supplier_name", "Lanka  Computers.") == normalize("supplier_name", "lanka computers")
    assert normalize("currency", " lkr ") == "LKR"
