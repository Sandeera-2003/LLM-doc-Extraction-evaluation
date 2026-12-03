"""Metrics checked against hand-calculated numbers on a tiny constructed run."""
import pytest

from src.evaluator import evaluate
from src.metrics import per_category, per_field, summarize
from src.schema import FIELDS

BASE = {"invoice_number": "A1", "supplier_name": "S", "customer_name": "C", "invoice_date": "2026-01-01",
        "due_date": None, "currency": "LKR", "subtotal": "100.00", "tax_amount": None,
        "discount_amount": None, "total_amount": "100.00"}  # 7 non-null, 3 null


def case(cid, cat="x"):
    return {"case_id": cid, "category": cat, "expected": BASE}


def ok(pred, lat=1.0, valid=True):
    return {"prediction": pred, "schema_valid": valid, "failed": False, "failure_reason": None, "latency_s": lat}


def build():
    cases = [case("A"), case("B"), case("C", "y"), case("D", "y")]
    results = {
        "A": ok(dict(BASE)),                                                         # perfect
        "B": ok({**BASE, "total_amount": "999.00", "due_date": "2026-02-01"}, 2.0),  # 1 wrong, 1 invented
        "C": ok({**BASE, "subtotal": None}, 3.0, valid=False),                       # 1 missed, schema invalid
        "D": {"prediction": None, "schema_valid": False, "failed": True, "failure_reason": "request_error", "latency_s": None},
    }
    return evaluate(cases, results)


def test_overall_metrics():
    f, d = build()
    s = summarize(f, d)
    assert s["documents"] == 4 and s["documents_failed"] == 1
    assert s["field_comparisons"] == 40
    # correct: A=10, B=8, C=9, D=0 -> 27
    assert s["field_accuracy"] == pytest.approx(27 / 40)
    assert s["exact_match_rate"] == pytest.approx(1 / 4)       # only A
    assert s["schema_valid_rate"] == pytest.approx(1 / 2)      # A,B valid; C invalid; D failed
    # TP (correct non-null) = A7 + B6 + C6 = 19 ; returned non-null = A7 + B8 + C6 + D0 = 21 ; expected non-null = 28
    assert s["precision"] == pytest.approx(19 / 21)
    assert s["recall"] == pytest.approx(19 / 28)
    p, r = 19 / 21, 19 / 28
    assert s["f1"] == pytest.approx(2 * p * r / (p + r))
    # expected-null fields: 3 per doc * 4 = 12 ; invented: 1 (B due_date) ; correct nulls: A3 + B2 + C3 = 8 (D failed)
    assert s["unsupported_fill_rate"] == pytest.approx(1 / 12)
    assert s["null_handling_accuracy"] == pytest.approx(8 / 12)
    assert s["latency_mean_s"] == pytest.approx(2.0)
    assert s["failure_reasons"] == {"request_error": 1}


def test_per_field_and_category():
    f, d = build()
    pf = per_field(f).set_index("field")
    assert pf.loc["total_amount", "accuracy"] == pytest.approx(2 / 4)   # A,C correct; B wrong; D failed
    assert pf.loc["due_date", "accuracy"] == pytest.approx(2 / 4)
    pc = per_category(f, d).set_index("category")
    assert pc.loc["x", "field_accuracy"] == pytest.approx(18 / 20)
    assert pc.loc["y", "failures"] == 1 and pc.loc["y", "field_accuracy"] == pytest.approx(9 / 20)
    assert list(pf.index) == FIELDS


def test_all_null_predictions_do_not_inflate_precision():
    cases = [case("A")]
    empty = {k: None for k in FIELDS}
    f, d = evaluate(cases, {"A": ok(empty)})
    s = summarize(f, d)
    assert s["field_accuracy"] == pytest.approx(3 / 10)  # only the three expected nulls
    assert s["precision"] is None and s["recall"] == 0.0
    assert s["null_handling_accuracy"] == 1.0
