# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0
# See LICENSE file for details.

"""
VisionIndex — Tree-based document retrieval powered by vision models.

Traditional RAG uses text extraction + vector similarity.
VisionIndex uses vision models + tree navigation.

Usage:
    from visionindex import VisionIndex

    vi = VisionIndex(
        extraction_model="ollama:ibm/granite-docling:258m",
        reasoning_model="ollama:gemma4:31b",
    )

    doc = vi.ingest("document.pdf")
    result = vi.query(doc, "What is the employment history?")
    print(result.table)
"""

__version__ = "0.1.0"

from visionindex.core import VisionIndex

__all__ = ["VisionIndex"]
