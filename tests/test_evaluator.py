"""Completion check: deliberately change predictions and confirm they are marked correctly."""
import copy

from src.evaluator import evaluate, evaluate_case
from src.extractor import interpret
from src.schema import FIELDS

EXPECTED = {
    "invoice_number": "INV-001", "supplier_name": "Lanka Computers", "customer_name": "ABC Solutions",
    "invoice_date": "2026-11-01", "due_date": None, "currency": "LKR", "subtotal": "10000.00",
    "tax_amount": "1800.00", "discount_amount": "500.00", "total_amount": "11300.00",
}
CASE = {"case_id": "DEV_001", "category": "clear_standard", "expected": EXPECTED, "distractors": [
    {"name": "balance_due", "field": "total_amount", "value": "5000.00", "pattern": "wrong_total_selected"}]}


def res(pred, valid=True, failed=False, reason=None):
    return {"prediction": pred, "schema_valid": valid, "failed": failed, "failure_reason": reason, "latency_s": 1.0}


def by_field(rows):
    return {r["field"]: r for r in rows}


def test_perfect_prediction():
    rows, doc = evaluate_case(CASE, res(copy.deepcopy(EXPECTED)))
    assert all(r["correct"] for r in rows) and doc["exact_match"]
    assert by_field(rows)["due_date"]["outcome"] == "correct_null"


def test_wrong_total_detected_with_pattern():
    pred = {**EXPECTED, "total_amount": "5000.00"}
    rows, doc = evaluate_case(CASE, res(pred))
    r = by_field(rows)["total_amount"]
    assert not r["correct"] and r["outcome"] == "wrong_value" and r["error_pattern"] == "wrong_total_selected"
    assert not doc["exact_match"] and doc["fields_correct"] == 9


def test_formatting_changes_are_accepted():
    pred = {**EXPECTED, "total_amount": "LKR 11,300.00", "invoice_date": "1 November 2026", "supplier_name": "lanka computers"}
    rows, doc = evaluate_case(CASE, res(pred))
    assert doc["exact_match"]


def test_invented_value_for_null_is_unsupported_fill():
    pred = {**EXPECTED, "due_date": "2026-11-30"}
    r = by_field(evaluate_case(CASE, res(pred))[0])["due_date"]
    assert r["outcome"] == "unsupported_fill" and not r["correct"] and r["error_pattern"] == "guessed_missing_date"


def test_missing_value_is_missed():
    pred = {**EXPECTED, "tax_amount": None}
    assert by_field(evaluate_case(CASE, res(pred))[0])["tax_amount"]["outcome"] == "missed_value"


def test_leading_zero_loss_is_error():
    case = {**CASE, "expected": {**EXPECTED, "invoice_number": "000123"}}
    pred = {**EXPECTED, "invoice_number": "123"}
    assert not by_field(evaluate_case(case, res(pred))[0])["invoice_number"]["correct"]


def test_failed_document_has_zero_correct_fields_even_for_null_expected():
    rows, doc = evaluate_case(CASE, res(None, valid=False, failed=True, reason="invalid_json"))
    assert doc["fields_correct"] == 0 and doc["failed"] and not doc["exact_match"]
    assert {r["error_pattern"] for r in rows} == {"invalid_output"}


def test_schema_invalid_blocks_exact_match_but_fields_still_scored():
    obj = {k: v for k, v in EXPECTED.items() if k != "due_date"}
    result = interpret(__import__("json").dumps(obj), None)
    assert result["schema_valid"] is False and not result["failed"]
    rows, doc = evaluate_case(CASE, {**result, "latency_s": 1})
    assert doc["fields_correct"] == 10 and not doc["exact_match"]


def test_missing_case_result_counts_as_not_run():
    _, doc_df = evaluate([CASE], {})
    assert doc_df.iloc[0]["failed"] and doc_df.iloc[0]["failure_reason"] == "not_run"


def test_interpret_handles_fences_and_garbage():
    import json
    ok = interpret("```json\n" + json.dumps(EXPECTED) + "\n```", None)
    assert ok["schema_valid"] and ok["prediction"]["invoice_number"] == "INV-001"
    assert interpret("sorry", None)["failure_reason"] == "invalid_json"
    assert interpret(None, "timeout")["failure_reason"] == "request_error"
    assert interpret("[1,2]", None)["failure_reason"] == "not_object"
    assert interpret(json.dumps({**EXPECTED, "total_amount": 11300.5}), None)["prediction"]["total_amount"] == "11300.5"
    assert set(ok["prediction"]) == set(FIELDS)
