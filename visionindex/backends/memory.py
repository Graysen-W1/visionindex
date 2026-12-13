# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — In-Memory Storage Backend.

Stores everything in dictionaries. Useful for testing and prototyping.
Data is lost when the process exits.
"""

import copy
from typing import Any, Dict, List, Optional

from visionindex.backends.base import BaseStorage
from visionindex.datatypes import DocumentIndex, PageData, TreeNode


class MemoryStorage(BaseStorage):
    """In-memory document index storage. No persistence."""

    def __init__(self):
        self._documents: Dict[str, DocumentIndex] = {}
        self._images: Dict[str, Dict[int, bytes]] = {}  # doc_id -> {page_num: bytes}

    async def save_document(self, doc: DocumentIndex) -> None:
        self._documents[doc.document_id] = copy.deepcopy(doc)

    async def load_document(self, document_id: str) -> Optional[DocumentIndex]:
        doc = self._documents.get(document_id)
        return copy.deepcopy(doc) if doc else None

    async def delete_document(self, document_id: str) -> None:
        self._documents.pop(document_id, None)
        self._images.pop(document_id, None)

    async def list_documents(self) -> List[Dict[str, Any]]:
        return [
            {
                "document_id": doc.document_id,
                "filename": doc.filename,
                "document_type": doc.document_type,
                "total_pages": doc.total_pages,
            }
            for doc in self._documents.values()
        ]

    async def get_page_data(self, document_id: str, page_number: int) -> Optional[PageData]:
        doc = self._documents.get(document_id)
        if not doc:
            return None
        for page in doc.pages:
            if page.page_number == page_number:
                return copy.deepcopy(page)
        return None

    async def get_pages_range(self, document_id: str, start: int, end: int) -> List[PageData]:
        doc = self._documents.get(document_id)
        if not doc:
            return []
        return [
            copy.deepcopy(p) for p in doc.pages
            if start <= p.page_number <= end
        ]

    async def get_tree(self, document_id: str) -> Optional[TreeNode]:
        doc = self._documents.get(document_id)
        return copy.deepcopy(doc.tree) if doc and doc.tree else None

    async def save_page_image(self, document_id: str, page_number: int, image_bytes: bytes) -> str:
        if document_id not in self._images:
            self._images[document_id] = {}
        self._images[document_id][page_number] = image_bytes
        return f"memory://{document_id}/page_{page_number}"

    async def get_page_image(self, document_id: str, page_number: int) -> Optional[bytes]:
        return self._images.get(document_id, {}).get(page_number)
