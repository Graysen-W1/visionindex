# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Hallucination Verification.

Cross-references extracted data against source page text to catch fabricated entries.
If a key field (employer name, medical provider, etc.) doesn't appear in the source,
the entry is flagged as hallucinated and dropped.

This is VisionIndex's automated hallucination detection — a capability that commercial
legal AI tools lack, per the Stanford Legal RAG Hallucinations Study (March 2025).
"""

import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Fields to verify per extraction type
VERIFICATION_FIELDS = {
    "employment": ["employer", "occupation", "job_title"],
    "medical": ["name", "specialty", "provider"],
    "education": ["school"],
    "symptoms": ["symptom"],
    "family": ["name", "relationship"],
    "personal_info": ["field", "value"],
    "witnesses": ["name"],
    "parties": ["name"],
    "violations": ["violation_id", "description"],
    "financial": ["item", "amount"],
    "timeline": ["event"],
    "contract_terms": ["obligation", "clause"],
    "general": ["information", "category"],
}


def verify_extraction(
    item: Dict,
    page_text: str,
    extraction_type: str = "general",
    page_num: int = 0,
) -> bool:
    """
    Verify that an extracted item's key fields actually appear in the source text.

    Returns True if verified (at least one key field found),
    False if likely hallucinated (no key fields match source).
    """
    if not page_text:
        return True  # no source to verify against — keep item

    if not isinstance(item, dict):
        return False

    page_text_lower = page_text.lower()
    fields_to_check = VERIFICATION_FIELDS.get(extraction_type, VERIFICATION_FIELDS["general"])

    for key in fields_to_check:
        val = str(item.get(key, "")).strip()
        if not val or len(val) <= 2 or val == "-":
            continue

        # Check if any word (length > 2) from the value appears in page text
        words = [w.lower() for w in val.split() if len(w) > 2]
        if not words:
            continue

        matches = sum(1 for w in words if w in page_text_lower)
        if matches >= 1:
            return True

    logger.info(
        "hallucination_detected: page=%d type=%s item=%s",
        page_num, extraction_type, str(item)[:120],
    )
    return False
