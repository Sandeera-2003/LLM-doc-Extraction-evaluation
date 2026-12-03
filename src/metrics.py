"""Metrics computed from the evaluator's field-level and document-level tables.

Definitions (see README / report):
  field_accuracy        correct comparisons / all comparisons (null==null counts as correct)
  exact_match           docs with all 10 fields correct AND schema-valid / docs
  precision             correct non-null / returned non-null
  recall                correct non-null / expected non-null
  f1                    harmonic mean of precision and recall
                        (a wrong non-null value is both a false positive and a false negative)
  schema_valid_rate     schema-valid docs / docs (failed docs count as invalid)
  unsupported_fill_rate expected null but a value was returned / expected null
  null_handling_acc     expected null and null returned / expected null
  Failed documents count as zero correct fields (strict scoring); their reasons are reported separately.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _div(a: float, b: float) -> Optional[float]:
    return float(a) / float(b) if b else None


def prf(field_df: pd.DataFrame) -> dict:
    expected_nn = field_df["expected_norm"].notna()
    predicted_nn = field_df["predicted_norm"].notna()
    tp = int((field_df["outcome"] == "correct_value").sum())
    precision = _div(tp, predicted_nn.sum())
    recall = _div(tp, expected_nn.sum())
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    elif precision is not None and recall is not None:
        f1 = 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def null_metrics(field_df: pd.DataFrame) -> dict:
    exp_null = field_df["expected_norm"].isna()
    n = int(exp_null.sum())
    return {
        "expected_null_fields": n,
        "unsupported_fill_rate": _div((field_df["outcome"] == "unsupported_fill").sum(), n),
        "null_handling_accuracy": _div((field_df["outcome"] == "correct_null").sum(), n),
    }


def summarize(field_df: pd.DataFrame, doc_df: pd.DataFrame) -> dict:
    lat = pd.to_numeric(doc_df["latency_s"], errors="coerce").dropna()
    failed = doc_df[doc_df["failed"]]
    out = {
        "documents": int(len(doc_df)),
        "documents_failed": int(doc_df["failed"].sum()),
        "failure_reasons": failed["failure_reason"].fillna("unknown").value_counts().to_dict(),
        "field_comparisons": int(len(field_df)),
        "field_accuracy": _div(field_df["correct"].sum(), len(field_df)),
        "exact_match_rate": _div(doc_df["exact_match"].sum(), len(doc_df)),
        "schema_valid_rate": _div(doc_df["schema_valid"].sum(), len(doc_df)),
        **prf(field_df),
        **null_metrics(field_df),
        "latency_mean_s": float(lat.mean()) if len(lat) else None,
        "latency_median_s": float(lat.median()) if len(lat) else None,
        "latency_p95_s": float(np.percentile(lat, 95)) if len(lat) else None,
    }
    return out


def per_field(field_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in field_df.groupby("field", sort=False):
        rows.append({"field": name, "n": len(g), "accuracy": _div(g["correct"].sum(), len(g)),
                     **prf(g), **null_metrics(g)})
    return pd.DataFrame(rows)


def per_category(field_df: pd.DataFrame, doc_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in field_df.groupby("category", sort=False):
        d = doc_df[doc_df["category"] == name]
        rows.append({
            "category": name,
            "documents": len(d),
            "field_accuracy": _div(g["correct"].sum(), len(g)),
            "exact_match_rate": _div(d["exact_match"].sum(), len(d)),
            "schema_valid_rate": _div(d["schema_valid"].sum(), len(d)),
            "failures": int(d["failed"].sum()),
            **prf(g),
            "unsupported_fill_rate": null_metrics(g)["unsupported_fill_rate"],
        })
    return pd.DataFrame(rows)


def pattern_counts(field_df: pd.DataFrame) -> pd.DataFrame:
    bad = field_df[field_df["error_pattern"].fillna("") != ""]
    if bad.empty:
        return pd.DataFrame(columns=["error_pattern", "count", "docs"])
    g = bad.groupby("error_pattern").agg(count=("field", "size"), docs=("case_id", "nunique"))
    return g.reset_index().sort_values("count", ascending=False)
