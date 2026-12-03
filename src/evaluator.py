"""Compare predictions with verified answers. No LLM dependency.

Input : cases (with `expected`) + results {case_id: {prediction, schema_valid, failed, ...}}
Output: field-level DataFrame and document-level DataFrame (see metrics.py for scores).
"""
from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from .error_analysis import classify_error
from .normalizer import normalize
from .schema import FIELDS


def _outcome(expected: Optional[str], predicted: Optional[str], failed: bool) -> str:
    if failed:
        return "failed_document"
    if expected is None and predicted is None:
        return "correct_null"
    if expected is None:
        return "unsupported_fill"
    if predicted is None:
        return "missed_value"
    return "correct_value" if expected == predicted else "wrong_value"


def evaluate_case(case: dict, result: dict) -> tuple[list[dict], dict]:
    """Score one document. `result` keys: prediction, schema_valid, failed, failure_reason, latency_s."""
    failed = bool(result.get("failed"))
    prediction = result.get("prediction") or {}
    schema_valid = bool(result.get("schema_valid")) and not failed
    rows = []
    for f in FIELDS:
        e_raw = case["expected"].get(f)
        p_raw = None if failed else prediction.get(f)
        e = normalize(f, e_raw)
        p = None if failed else normalize(f, p_raw)
        outcome = _outcome(e, p, failed)
        correct = outcome in ("correct_value", "correct_null")
        rows.append({
            "case_id": case["case_id"],
            "category": case.get("category", ""),
            "field": f,
            "expected": e_raw,
            "predicted": p_raw,
            "expected_norm": e,
            "predicted_norm": p,
            "correct": correct,
            "outcome": outcome,
            "error_pattern": classify_error(f, outcome, e, p, case, result.get("failure_reason")),
        })
    n_correct = sum(r["correct"] for r in rows)
    doc = {
        "case_id": case["case_id"],
        "category": case.get("category", ""),
        "document": case.get("document", ""),
        "attempted": True,
        "failed": failed,
        "failure_reason": result.get("failure_reason"),
        "schema_valid": schema_valid,
        "latency_s": result.get("latency_s"),
        "fields_correct": n_correct,
        "fields_total": len(FIELDS),
        "exact_match": bool(n_correct == len(FIELDS) and schema_valid),
    }
    return rows, doc


def evaluate(cases: list[dict], results: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every case. A case with no result at all is treated as a failed (unattempted) document."""
    field_rows, doc_rows = [], []
    for case in cases:
        res = results.get(case["case_id"]) or {"failed": True, "failure_reason": "not_run"}
        rows, doc = evaluate_case(case, res)
        field_rows.extend(rows)
        doc_rows.append(doc)
    return pd.DataFrame(field_rows), pd.DataFrame(doc_rows)
