# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Core API.

The main entry point for ingesting documents and querying them.

Usage:
    vi = VisionIndex(
        extraction_model="ollama:ibm/granite-docling:258m",
        reasoning_model="ollama:gemma4:31b",
    )
    doc = await vi.ingest("document.pdf")
    result = await vi.query(doc.document_id, "What is the employment history?")
"""

import asyncio
import base64
import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from visionindex.config import VisionIndexConfig
from visionindex.datatypes import DocumentIndex, PageData, TreeNode, QueryResult
from visionindex.models.base import BaseVisionModel, BaseReasoningModel
from visionindex.verification import verify_extraction
from visionindex.tree_builder import build_tree_from_pages, tree_to_summary


class VisionIndex:
    """
    Tree-based document retrieval powered by vision models.

    Ingests documents by reading each page visually, building a structural tree,
    and storing structured data. Queries navigate the tree and use a reasoning
    model to answer from the stored data + original page images.
    """

    def __init__(
        self,
        extraction_model: str = "ollama:ibm/granite-docling:258m",
        reasoning_model: str = "ollama:gemma4:31b",
        storage: str = "sqlite:///visionindex.db",
        config: Optional[VisionIndexConfig] = None,
        **kwargs,
    ):
        self.config = config or VisionIndexConfig()

        # Override config with constructor args
        self.config.extraction_model = extraction_model
        self.config.reasoning_model = reasoning_model

        # Initialize models
        self._extraction_model = self._create_vision_model(extraction_model)
        self._reasoning_model = self._create_reasoning_model(reasoning_model)

        # Initialize storage
        self._storage = self._create_storage(storage)

    def _create_vision_model(self, model_spec: str) -> BaseVisionModel:
        """Create a vision model from a spec string like 'ollama:model_name'."""
        if model_spec.startswith("ollama:"):
            from visionindex.models.ollama import OllamaVisionModel
            model_name = model_spec[7:]  # strip "ollama:"
            return OllamaVisionModel(
                model_name=model_name,
                base_url=self.config.ollama_base_url,
                timeout=self.config.extraction_timeout,
            )
        else:
            raise ValueError(f"Unsupported model backend: {model_spec}. Use 'ollama:model_name'")

    def _create_reasoning_model(self, model_spec: str) -> BaseReasoningModel:
        """Create a reasoning model from a spec string."""
        if model_spec.startswith("ollama:"):
            from visionindex.models.ollama import OllamaReasoningModel
            model_name = model_spec[7:]
            return OllamaReasoningModel(
                model_name=model_name,
                base_url=self.config.ollama_base_url,
                timeout=self.config.reasoning_timeout,
            )
        else:
            raise ValueError(f"Unsupported model backend: {model_spec}. Use 'ollama:model_name'")

    def _create_storage(self, storage_spec: str):
        """Create a storage backend from a spec string."""
        if storage_spec.startswith("sqlite:"):
            from visionindex.backends.sqlite import SQLiteStorage
            db_path = storage_spec.replace("sqlite:///", "").replace("sqlite://", "")
            return SQLiteStorage(db_path)
        elif storage_spec.startswith("postgres:"):
            from visionindex.backends.postgres import PostgresStorage
            return PostgresStorage(storage_spec)
        elif storage_spec == "memory":
            from visionindex.backends.memory import MemoryStorage
            return MemoryStorage()
        else:
            raise ValueError(f"Unsupported storage: {storage_spec}")

    # ── Ingestion ─────────────────────────────────────────────────────────────

    async def ingest(
        self,
        file_path: str,
        document_type: str = "auto",
        callback=None,
    ) -> DocumentIndex:
        """
        Ingest a document: read every page visually, build tree, store structured data.

        Args:
            file_path: path to PDF file
            document_type: document type (auto-detected if "auto")
            callback: optional async callable for progress updates

        Returns:
            DocumentIndex with full tree and page data
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        document_id = str(uuid.uuid4())
        total_pages = self._get_page_count(file_path)

        if callback:
            await callback(f"Starting ingestion: {path.name} ({total_pages} pages)")

        # Step 1: Render and extract each page
        pages = await self._extract_all_pages(file_path, total_pages, document_id, callback)

        # Step 2: Build tree from extracted headings (no LLM needed)
        tree = build_tree_from_pages(pages, total_pages)

        # Step 3: Auto-detect document type if needed
        if document_type == "auto":
            document_type = self._detect_document_type(pages)

        # Step 4: Generate fingerprint
        fingerprint = self._generate_fingerprint(pages, path.name, document_type)

        # Step 5: Create and save document index
        doc = DocumentIndex(
            document_id=document_id,
            filename=path.name,
            document_type=document_type,
            total_pages=total_pages,
            tree=tree,
            pages=pages,
            fingerprint=fingerprint,
        )

        await self._storage.save_document(doc)

        if callback:
            await callback(f"Ingestion complete: {len(pages)} pages indexed, tree built with {self._count_nodes(tree)} nodes")

        return doc

    async def _extract_all_pages(
        self, file_path: str, total_pages: int, document_id: str, callback=None
    ) -> List[PageData]:
        """Extract structured data from all pages using configured pipeline."""
        mode = self.config.pipeline_mode

        if mode == "http":
            pages, raw_dict = await self._extract_http(file_path, total_pages, callback)
        elif mode == "standard":
            pages, raw_dict = await self._extract_standard(file_path, total_pages, callback)
        elif mode == "vlm":
            pages, raw_dict = await self._extract_vlm(file_path, total_pages, callback)
        else:
            raise ValueError(f"Unknown pipeline_mode: {mode}. Use 'http', 'standard', or 'vlm'.")

        # Store page images if configured (needed for query-time vision)
        if self.config.store_page_images:
            if callback:
                await callback("Storing page images...")
            for page_num in range(1, total_pages + 1):
                image_b64, image_bytes = self._render_page(file_path, page_num)
                if image_bytes:
                    image_path = await self._storage.save_page_image(
                        document_id, page_num, image_bytes
                    )
                    for page in pages:
                        if page.page_number == page_num:
                            page.image_path = image_path
                            break

        table_count = sum(len(p.tables) for p in pages)
        checkbox_count = sum(len(p.checkboxes) for p in pages)
        if callback:
            await callback(
                f"Extracted {len(pages)} pages: "
                f"{table_count} tables, {checkbox_count} checkboxes"
            )

        return pages

    async def _extract_http(
        self, file_path: str, total_pages: int, callback=None
    ) -> Tuple[List[PageData], Dict[str, Any]]:
        """Extract via docling-serve HTTP API (GPU container)."""
        from visionindex.extractor import extract_document_http

        if callback:
            await callback(
                f"Sending {total_pages} pages to docling-serve (GPU)..."
            )

        pages, raw_dict = await asyncio.to_thread(
            extract_document_http, file_path, self.config.docling_url
        )
        return pages, raw_dict

    async def _extract_standard(
        self, file_path: str, total_pages: int, callback=None
    ) -> Tuple[List[PageData], Dict[str, Any]]:
        """Extract using Docling standard pipeline (layout + TableFormer)."""
        from visionindex.extractor import extract_document_standard

        if callback:
            await callback(
                f"Running Docling standard pipeline (TableFormer) on {total_pages} pages..."
            )

        pages, raw_dict = await asyncio.to_thread(
            extract_document_standard, file_path, self.config.use_gpu
        )
        return pages, raw_dict

    async def _extract_vlm(
        self, file_path: str, total_pages: int, callback=None
    ) -> Tuple[List[PageData], Dict[str, Any]]:
        """Extract using Docling VLM pipeline (Granite-Docling via Ollama)."""
        from visionindex.extractor import extract_document

        if callback:
            await callback(
                f"Running Docling VLM extraction on {total_pages} pages..."
            )

        ollama_url = self.config.ollama_base_url
        model_name = self.config.extraction_model.replace("ollama:", "")

        pages, raw_dict = await asyncio.to_thread(
            extract_document, file_path, ollama_url, model_name
        )
        return pages, raw_dict

    def _render_page(self, file_path: str, page_num: int):
        """Render a PDF page as base64 PNG. Returns (base64_str, raw_bytes)."""
        import pypdfium2 as pdfium
        from PIL import Image
        import io

        try:
            pdf = pdfium.PdfDocument(file_path)
            if page_num > len(pdf):
                return "", b""
            page = pdf[page_num - 1]
            bitmap = page.render(scale=self.config.image_scale)
            pil_image = bitmap.to_pil()
            # Convert PIL image to PNG bytes
            buf = io.BytesIO()
            pil_image.save(buf, format="PNG")
            img_bytes = buf.getvalue()
            return base64.b64encode(img_bytes).decode("utf-8"), img_bytes
        except Exception:
            return "", b""

    def _get_page_count(self, file_path: str) -> int:
        """Get total pages in a PDF."""
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(file_path)
        return len(pdf)

    # Extraction is now handled by Docling VLM pipeline (see extractor.py)
    # The pipeline reads pages visually, parses DocTags, returns structured PageData

    def _count_nodes(self, node: TreeNode) -> int:
        """Count total nodes in tree."""
        count = 1
        for child in node.children:
            count += self._count_nodes(child)
        return count

    # ── Document Type Detection ───────────────────────────────────────────────

    def _detect_document_type(self, pages: List[PageData]) -> str:
        """Auto-detect document type from page content."""
        # Check first 3 pages for type indicators
        first_pages_text = " ".join(
            " ".join(p.text_blocks) for p in pages[:3]
        ).lower()

        if any(w in first_pages_text for w in ["affidavit", "plaintiff fact sheet", "sworn statement"]):
            return "affidavit"
        if any(w in first_pages_text for w in ["deposition", "oral examination", "q:", "a:"]):
            return "deposition"
        if any(w in first_pages_text for w in ["agreement", "contract", "consent decree", "whereas"]):
            return "contract"
        if any(w in first_pages_text for w in ["permit", "notice of violation", "compliance report"]):
            return "regulatory"
        if any(w in first_pages_text for w in ["brief", "motion", "memorandum of law"]):
            return "case_brief"

        return "other"

    # ── Fingerprint ───────────────────────────────────────────────────────────

    def _generate_fingerprint(self, pages: List[PageData], filename: str, doc_type: str) -> str:
        """Generate a ~20 token fingerprint for Level 0 document selection."""
        # Collect headings from first few pages
        headings = []
        for page in pages[:5]:
            headings.extend(page.headings)

        heading_str = ", ".join(headings[:5]) if headings else "no sections detected"
        return f"{doc_type} | {filename} | {heading_str}"

    # ── Query ─────────────────────────────────────────────────────────────────

    async def query(
        self,
        document_id: str,
        query: str,
        section: Optional[str] = None,
    ) -> QueryResult:
        """
        Query a document using tree navigation + stored structured data.

        Flow:
          1. Navigate tree to find relevant sections
          2. Collect stored page data (text, tables, checkboxes)
          3. Build context from structured data
          4. Send to reasoning model (with page images as backup)

        Args:
            document_id: ID of an ingested document
            query: the user's question
            section: optional section hint (e.g., "employment", "medical")

        Returns:
            QueryResult with structured data and formatted content
        """
        doc = await self._storage.load_document(document_id)
        if not doc or not doc.tree:
            return QueryResult(content="Document not found or not indexed.")

        # Step 1: Navigate tree to find relevant sections
        summary = tree_to_summary(doc.tree)
        selected_ids = await self._reasoning_model.select_nodes(query, summary)

        if not selected_ids:
            selected_ids = [doc.tree.node_id]

        # Step 2: Get page ranges for selected nodes
        target_pages = set()
        self._collect_pages(doc.tree, selected_ids, target_pages)

        if not target_pages:
            target_pages = set(range(1, doc.total_pages + 1))

        target_pages = sorted(target_pages)[:self.config.max_query_pages]

        # Step 3: Build context from stored structured data
        structured_context = self._build_structured_context(doc, target_pages)

        # Step 4: Get page images as visual backup for reasoning
        images = []
        for page_num in target_pages:
            img_bytes = await self._storage.get_page_image(document_id, page_num)
            if img_bytes:
                images.append(base64.b64encode(img_bytes).decode("utf-8"))

        # Step 5: Send to reasoning model with both structured data + images
        context = (
            f"Document: {doc.filename} (type: {doc.document_type})\n"
            f"Pages: {target_pages}\n"
        )
        if section:
            context += f"Focus on: {section} section\n"

        prompt = (
            f"{context}\n"
            f"EXTRACTED DOCUMENT DATA:\n{structured_context}\n\n"
            f"Question: {query}\n\n"
            f"Answer using the extracted data above. "
            f"If page images are provided, use them to verify or supplement. "
            f"If the question asks for a list or history, return a formatted markdown table. "
            f"Only include information from the document. Never fabricate."
        )

        response = await self._reasoning_model.reason(
            query=query,
            context=prompt,
            images=images if images else None,
        )

        return QueryResult(
            content=response,
            pages_used=target_pages,
            verified=True,
            tool_used="structured_query",
        )

    def _build_structured_context(
        self, doc: DocumentIndex, target_pages: List[int]
    ) -> str:
        """Build a text context from stored structured page data."""
        from visionindex.extractor import pages_to_markdown

        relevant_pages = [p for p in doc.pages if p.page_number in target_pages]

        parts = []
        for page in relevant_pages:
            page_parts = [f"--- Page {page.page_number} ---"]

            if page.headings:
                for h in page.headings:
                    page_parts.append(f"## {h}")

            for block in page.text_blocks:
                page_parts.append(block)

            if page.tables:
                for i, table in enumerate(page.tables):
                    if table.get("headers"):
                        header_row = "| " + " | ".join(table["headers"]) + " |"
                        sep_row = "| " + " | ".join(["---"] * len(table["headers"])) + " |"
                        page_parts.append(header_row)
                        page_parts.append(sep_row)
                        for row in table.get("rows", []):
                            page_parts.append("| " + " | ".join(row) + " |")

            if page.checkboxes:
                for cb in page.checkboxes:
                    mark = "[x]" if cb.get("checked") else "[ ]"
                    page_parts.append(f"{mark} {cb.get('label', '')}")

            parts.append("\n".join(page_parts))

        return "\n\n".join(parts)

    def _collect_pages(self, node: TreeNode, selected_ids: List[str], pages: set):
        """Collect page numbers for selected tree nodes."""
        if node.node_id in selected_ids:
            for p in node.page_range():
                pages.add(p)
        for child in node.children:
            self._collect_pages(child, selected_ids, pages)

    # ── Utility ───────────────────────────────────────────────────────────────

    async def get_tree(self, document_id: str) -> Optional[TreeNode]:
        """Get the document tree for inspection."""
        doc = await self._storage.load_document(document_id)
        return doc.tree if doc else None

    async def get_page(self, document_id: str, page_number: int) -> Optional[PageData]:
        """Get extracted data for a specific page."""
        return await self._storage.get_page_data(document_id, page_number)
