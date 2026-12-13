# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Document Extraction via Docling.

Supports two pipelines:

  1. STANDARD pipeline (default) — Docling's built-in layout analysis + TableFormer.
     Fast (~10s GPU, ~50s CPU), detects tables, headings, checkboxes, lists.
     No external model calls needed.

  2. VLM pipeline — Granite-Docling-258M via Ollama.
     Slower, sends each page image to a vision model.
     Better for handwritten or unusual layouts.

VisionIndex adds:
  - Tree building from section headers
  - Page-level data storage
  - Structured table extraction as JSON
  - Checkbox extraction (selected/unselected)
  - Hallucination verification
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from visionindex.datatypes import PageData, TreeNode

logger = logging.getLogger(__name__)


# ── Docling-Serve HTTP Pipeline (GPU, recommended) ──────────────────────────

def extract_document_http(
    file_path: str,
    docling_url: str = "http://localhost:5001",
    timeout: int = 300,
) -> Tuple[List[PageData], Dict[str, Any]]:
    """
    Extract structured data from a PDF via docling-serve HTTP API.

    This is the recommended mode ��� docling-serve runs as a separate container
    with GPU access. The backend stays lean (no Docling/PyTorch dependency).

    Args:
        file_path: path to PDF file
        docling_url: base URL of docling-serve (e.g., http://docling:5001)
        timeout: request timeout in seconds

    Returns:
        Tuple of (pages: List[PageData], raw_dict: dict)
    """
    logger.info("Starting docling-serve extraction: %s", file_path)

    with open(file_path, "rb") as f:
        response = httpx.post(
            f"{docling_url}/v1/convert/file",
            files={"files": (Path(file_path).name, f, "application/pdf")},
            data={"to_formats": "json"},
            timeout=timeout,
        )
        response.raise_for_status()

    result = response.json()

    # docling-serve wraps the structured dict inside document.json_content
    doc_wrapper = result.get("document", result)
    raw_dict = doc_wrapper.get("json_content", doc_wrapper)

    texts = raw_dict.get("texts", [])
    tables = raw_dict.get("tables", [])
    processing_time = result.get("processing_time", "?")
    logger.info(
        "docling-serve extraction complete in %ss: %d text items, %d tables",
        processing_time, len(texts), len(tables),
    )

    labels = {}
    for t in texts:
        label = t.get("label", "unknown")
        labels[label] = labels.get(label, 0) + 1
    logger.info("Text labels: %s", labels)

    pages = _build_pages_from_docling(None, raw_dict)

    return pages, raw_dict


# ── Standard Pipeline (TableFormer, local) ───────────────────────────────────

def create_standard_converter(use_gpu: bool = True):
    """
    Create a Docling DocumentConverter using the STANDARD pipeline.

    This uses Docling's built-in layout analysis (DocLayNet DETR) + TableFormer
    for table structure recognition. No external model calls needed.

    Args:
        use_gpu: attempt CUDA acceleration (falls back to CPU if unavailable)
    """
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter, PdfFormatOption

    try:
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            TableFormerMode,
        )
        from docling.datamodel.accelerator_options import (
            AcceleratorDevice,
            AcceleratorOptions,
        )

        pipeline_options = PdfPipelineOptions()
        if use_gpu:
            pipeline_options.accelerator_options = AcceleratorOptions(
                device=AcceleratorDevice.CUDA
            )
        pipeline_options.table_structure_options.mode = TableFormerMode.FAST

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                ),
            }
        )
        logger.info("Standard pipeline configured (TableFormer FAST, GPU=%s)", use_gpu)
    except ImportError:
        logger.warning("Pipeline options not available, using default converter")
        converter = DocumentConverter()

    return converter


def extract_document_standard(
    file_path: str,
    use_gpu: bool = True,
) -> Tuple[List[PageData], Dict[str, Any]]:
    """
    Extract structured data from a PDF using Docling's standard pipeline.

    Uses layout analysis (DocLayNet) + TableFormer for table detection.
    Handles text, headings, tables, checkboxes, and list items.

    Returns:
        Tuple of (pages: List[PageData], raw_dict: dict)
    """
    converter = create_standard_converter(use_gpu=use_gpu)

    logger.info("Starting Docling STANDARD extraction: %s", file_path)
    result = converter.convert(file_path)
    doc = result.document

    raw_dict = doc.export_to_dict()

    texts = raw_dict.get("texts", [])
    tables = raw_dict.get("tables", [])
    logger.info(
        "Standard extraction complete: %d text items, %d tables",
        len(texts), len(tables),
    )

    # Log label distribution
    labels = {}
    for t in texts:
        label = t.get("label", "unknown")
        labels[label] = labels.get(label, 0) + 1
    logger.info("Text labels: %s", labels)

    pages = _build_pages_from_docling(doc, raw_dict)

    return pages, raw_dict


# ── VLM Pipeline (Granite-Docling via Ollama) ────────────────────────────────

def create_docling_converter(
    ollama_url: str = "http://localhost:11434",
    model_name: str = "ibm/granite-docling:258m",
    timeout: int = 120,
    scale: float = 1.0,
):
    """
    Create a Docling DocumentConverter configured to use Granite-Docling via Ollama.

    Returns a converter that processes PDFs through the vision model pipeline.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        VlmPipelineOptions,
        ApiVlmOptions,
        ResponseFormat,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.pipeline.vlm_pipeline import VlmPipeline
    from pydantic import AnyUrl

    pipeline_options = VlmPipelineOptions(
        enable_remote_services=True,  # Required for Ollama HTTP calls (localhost)
        vlm_options=ApiVlmOptions(
            url=AnyUrl(f"{ollama_url}/v1/chat/completions"),
            params={
                "model": model_name,
                "max_tokens": 8192,  # tables need many OTSL tokens — default may truncate
                "num_ctx": 8192,
            },
            prompt="Convert this page to docling.",
            timeout=timeout,
            scale=2.0,  # higher resolution for better table detection
            temperature=0.0,
            response_format=ResponseFormat.DOCTAGS,
        ),
    )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=pipeline_options,
            ),
        }
    )

    return converter


def extract_document(
    file_path: str,
    ollama_url: str = "http://localhost:11434",
    model_name: str = "ibm/granite-docling:258m",
) -> Tuple[List[PageData], Dict[str, Any]]:
    """
    Extract structured data from a PDF using Docling + Granite-Docling vision.

    Returns:
        Tuple of (pages: List[PageData], raw_dict: dict)
        - pages: structured page data with headings, tables, text
        - raw_dict: full Docling export dict for debugging/storage
    """
    converter = create_docling_converter(ollama_url, model_name)

    logger.info("Starting Docling VLM extraction: %s", file_path)
    result = converter.convert(file_path)
    doc = result.document

    # Debug: check raw markdown output for table presence
    md = doc.export_to_markdown()
    table_count_in_md = md.count("|---|")
    logger.info("Docling markdown contains %d table separators", table_count_in_md)
    if table_count_in_md > 0:
        # Find first table in markdown
        for line in md.split("\n"):
            if "|---|" in line or ("|" in line and line.count("|") >= 3):
                logger.info("Sample table line: %s", line[:120])
                break

    # Export full structured dict
    raw_dict = doc.export_to_dict()

    # Build page-level data
    pages = _build_pages_from_docling(doc, raw_dict)

    logger.info("Extraction complete: %d pages, %d tables",
                len(pages), len(raw_dict.get("tables", [])))

    return pages, raw_dict


def _build_pages_from_docling(doc, raw_dict: dict) -> List[PageData]:
    """
    Convert Docling document into per-page structured PageData objects.

    Uses bounding box coordinates to sort items in true reading order
    and groups questions with their adjacent checkbox answers.
    """
    # Collect items per page with bounding boxes
    page_items: Dict[int, list] = {}

    for item in raw_dict.get("texts", []):
        page_num = _get_page_num(item)
        if page_num not in page_items:
            page_items[page_num] = []
        bbox = _get_bbox(item)
        page_items[page_num].append({
            "label": item.get("label", ""),
            "text": item.get("text", ""),
            "y_pos": bbox["t"] if bbox else 0,
            "x_pos": bbox["l"] if bbox else 0,
        })

    # Build PageData per page with spatial ordering
    pages_map: Dict[int, PageData] = {}

    for page_num in sorted(page_items.keys()):
        items = page_items[page_num]
        # Sort by vertical position (BOTTOMLEFT: higher t = higher on page)
        items.sort(key=lambda x: (-x["y_pos"], x["x_pos"]))

        page = PageData(page_number=page_num)
        pages_map[page_num] = page

        current_question = None

        for item in items:
            label = item["label"]
            text = item["text"]

            if label == "page_footer":
                continue

            if "header" in label or label == "title":
                page.headings.append(text)
                current_question = None
            elif label == "checkbox_selected":
                # Group with preceding question
                if current_question:
                    page.checkboxes.append({
                        "question": current_question,
                        "label": text,
                        "checked": True,
                    })
                else:
                    page.checkboxes.append({"label": text, "checked": True})
                current_question = None
            elif label == "checkbox_unselected":
                if current_question:
                    page.checkboxes.append({
                        "question": current_question,
                        "label": text,
                        "checked": False,
                    })
                # Don't clear current_question — the selected checkbox may come next
                continue
            elif label == "list_item":
                page.text_blocks.append(f"• {text}")
                current_question = text
            else:
                page.text_blocks.append(text)
                current_question = text

    # Process tables
    for table in raw_dict.get("tables", []):
        page_num = _get_page_num(table)
        if page_num not in pages_map:
            pages_map[page_num] = PageData(page_number=page_num)
        table_data = _parse_table(table)
        if table_data:
            pages_map[page_num].tables.append(table_data)

    return [pages_map[p] for p in sorted(pages_map.keys())]


def _get_page_num(item: dict) -> int:
    """Extract page number from a Docling item's provenance."""
    prov = item.get("prov", [])
    if prov and isinstance(prov, list) and len(prov) > 0:
        return prov[0].get("page_no", 1)
    return 1


def _get_bbox(item: dict) -> Optional[Dict[str, float]]:
    """Extract bounding box from a Docling item's provenance."""
    prov = item.get("prov", [])
    if prov and isinstance(prov, list) and len(prov) > 0:
        return prov[0].get("bbox")
    return None


def _parse_table(table: dict) -> Optional[Dict[str, Any]]:
    """Parse a Docling table into a structured dict with headers and rows."""
    data = table.get("data", {})
    grid = data.get("grid", [])

    if not grid:
        return None

    headers = []
    rows = []

    for row_idx, row in enumerate(grid):
        cells = []
        is_header_row = False
        for cell in row:
            cell_text = cell.get("text", "") if isinstance(cell, dict) else str(cell)
            is_header = cell.get("is_header", False) if isinstance(cell, dict) else False
            if is_header:
                is_header_row = True
            cells.append(cell_text)

        if is_header_row or row_idx == 0:
            headers = cells
        else:
            rows.append(cells)

    return {
        "headers": headers,
        "rows": rows,
        "num_rows": len(rows),
        "num_cols": len(headers),
    }


def pages_to_markdown(pages: List[PageData]) -> str:
    """Convert PageData list to a readable Markdown document."""
    sections = []
    for page in pages:
        parts = []
        for heading in page.headings:
            parts.append(f"## {heading}")
        for block in page.text_blocks:
            parts.append(block)
        for table in page.tables:
            if table.get("headers"):
                header_row = "| " + " | ".join(table["headers"]) + " |"
                sep_row = "| " + " | ".join(["---"] * len(table["headers"])) + " |"
                parts.append(header_row)
                parts.append(sep_row)
                for row in table.get("rows", []):
                    parts.append("| " + " | ".join(row) + " |")
        if parts:
            sections.append(f"### Page {page.page_number}\n" + "\n".join(parts))
    return "\n\n".join(sections)
