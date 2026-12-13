# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Default Configuration

All settings can be overridden via VisionIndex constructor or environment variables.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class VisionIndexConfig:
    """Configuration for a VisionIndex instance."""

    # ── Model Settings ────────────────────────────────────────
    # Extraction model: reads page images → structured output (DocTags)
    # Should be small/fast — runs on every page during ingestion
    extraction_model: str = "ollama:ibm/granite-docling:258m"

    # Reasoning model: answers queries using extracted page data + images
    # Should be capable — runs at query time on selected pages only
    reasoning_model: str = "ollama:gemma4:31b"

    # Ollama base URL (for ollama: prefixed models)
    ollama_base_url: str = "http://localhost:11434"

    # ── Pipeline Settings ──────────────────────────────────────
    # "http" = docling-serve container with GPU (recommended)
    # "standard" = Docling local, layout + TableFormer (CPU fallback)
    # "vlm" = Granite-Docling via Ollama (slower, better for handwritten)
    pipeline_mode: str = "http"

    # docling-serve URL (for http pipeline mode)
    docling_url: str = "http://localhost:5001"

    # Use GPU for standard pipeline (falls back to CPU if unavailable)
    use_gpu: bool = True

    # ── Ingestion Settings ────────────────────────────────────
    # Max concurrent page extractions during ingestion
    ingestion_concurrency: int = 4

    # Image rendering scale (1.0 = actual size, 2.0 = 2x resolution)
    image_scale: float = 1.5

    # Timeout per page extraction (seconds)
    extraction_timeout: int = 120

    # ── Tree Settings ─────────────────────────────────────────
    # Maximum depth of the document tree
    max_tree_depth: int = 5

    # ── Query Settings ────────────────────────────────────────
    # Max pages to send to reasoning model per query
    max_query_pages: int = 10

    # Timeout per reasoning model call (seconds)
    reasoning_timeout: int = 180

    # Enable hallucination verification (cross-reference check)
    verify_extractions: bool = True

    # ── Storage Settings ──────────────────────────────────────
    # Default storage backend
    storage_backend: str = "sqlite"

    # SQLite database path (for sqlite backend)
    sqlite_path: str = "visionindex.db"

    # PostgreSQL DSN (for postgres backend)
    postgres_dsn: Optional[str] = None

    # Store original page images for vision-based querying
    store_page_images: bool = True

    # Image storage directory
    image_storage_path: str = "./visionindex_images"
