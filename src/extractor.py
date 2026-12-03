"""Combine document + prompt, call the LLM, parse and validate the response."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .document_loader import load_pages
from .schema import validate_prediction


@dataclass
class ExtractionResult:
    raw_text: Optional[str] = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    latency_s: float = 0.0
    model: str = ""
    usage: dict = field(default_factory=dict)
    n_pages: int = 0


def parse_response(text: Optional[str]) -> tuple[Optional[Any], Optional[str]]:
    """Parse model text into a Python object. Returns (obj, failure_reason)."""
    if text is None or not text.strip():
        return None, "empty_response"
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I)
    for candidate in (t, t[t.find("{"): t.rfind("}") + 1] if "{" in t and "}" in t else ""):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        return (obj, None) if isinstance(obj, dict) else (None, "not_object")
    return None, "invalid_json"


def interpret(raw_text: Optional[str], error: Optional[str]) -> dict:
    """Turn a raw response (or request error) into a scoreable record. Pure function, no LLM call."""
    if error:
        return {"prediction": None, "schema_valid": False, "schema_errors": [],
                "failed": True, "failure_reason": "request_error"}
    obj, reason = parse_response(raw_text)
    if reason:
        return {"prediction": None, "schema_valid": False, "schema_errors": [reason],
                "failed": True, "failure_reason": reason}
    prediction, valid, errors = validate_prediction(obj)
    return {"prediction": prediction, "schema_valid": valid, "schema_errors": errors,
            "failed": False, "failure_reason": None if valid else "schema_invalid"}


def extract(path: str | Path, prompt: str, client, doc_cfg: dict, context: Optional[dict] = None) -> ExtractionResult:
    """Load invoice -> prepare pages -> send with prompt -> return raw response (+ timing/errors)."""
    t0 = time.perf_counter()
    try:
        pages = load_pages(path, dpi=doc_cfg.get("dpi", 150), max_side=doc_cfg.get("max_side_px", 2000),
                           max_pages=doc_cfg.get("max_pages", 2))
    except Exception as exc:
        return ExtractionResult(error=f"document load failed: {exc}", error_type="DocumentLoadError",
                                latency_s=time.perf_counter() - t0, model=getattr(client, "model", ""))
    resp = client.complete(prompt, pages, context)
    return ExtractionResult(raw_text=resp.text, error=resp.error, error_type=resp.error_type,
                            latency_s=time.perf_counter() - t0, model=resp.model, usage=resp.usage,
                            n_pages=len(pages))
