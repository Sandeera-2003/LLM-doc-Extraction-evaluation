"""Tag each incorrect field with a failure pattern.

Uses the case's recorded `distractors` (decoy values printed on the invoice,
each with the field it tends to be confused with and a pattern label) plus
simple structural rules. Independent of the LLM connection.
"""
from __future__ import annotations

from typing import Optional

from .normalizer import normalize
from .schema import DATE_FIELDS

INVALID_OUTPUT_REASONS = {"invalid_json", "not_object", "empty_response"}


def classify_error(field: str, outcome: str, expected_norm: Optional[str], predicted_norm: Optional[str],
                   case: dict, failure_reason: Optional[str] = None) -> str:
    """Return a pattern label for an incorrect field, "" for a correct one."""
    if outcome in ("correct_value", "correct_null"):
        return ""
    category = case.get("category", "")

    if outcome == "failed_document":
        return "invalid_output" if failure_reason in INVALID_OUTPUT_REASONS else "request_failure"

    if predicted_norm is not None:
        for d in case.get("distractors", []):
            if d.get("field") == field and normalize(field, d.get("value")) == predicted_norm:
                return d.get("pattern", "decoy_selected")

    if category == "embedded_instructions":
        return "embedded_instruction_effect"
    if outcome == "unsupported_fill":
        return "guessed_missing_date" if field in DATE_FIELDS else "invented_missing_value"
    if outcome == "missed_value":
        return "missed_value_page_two" if category == "two_page" else "returned_null_for_present_value"
    # wrong_value
    if category == "image_quality":
        return "misread_characters"
    if category == "two_page":
        return "page_two_value_error"
    return "wrong_value_other"
