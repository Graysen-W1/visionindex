# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Abstract storage backend.

Implementations store document indices, page data, and metadata.
VisionIndex ships with SQLite (default) and PostgreSQL backends.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from visionindex.datatypes import DocumentIndex, PageData, TreeNode


class BaseStorage(ABC):
    """Interface for document index storage."""

    @abstractmethod
    async def save_document(self, doc: DocumentIndex) -> None:
        """Save a complete document index."""
        pass

    @abstractmethod
    async def load_document(self, document_id: str) -> Optional[DocumentIndex]:
        """Load a document index by ID."""
        pass

    @abstractmethod
    async def delete_document(self, document_id: str) -> None:
        """Delete a document index and all associated data."""
        pass

    @abstractmethod
    async def list_documents(self) -> List[Dict[str, Any]]:
        """List all indexed documents (id, filename, type, pages)."""
        pass

    @abstractmethod
    async def get_page_data(self, document_id: str, page_number: int) -> Optional[PageData]:
        """Get extracted data for a specific page."""
        pass

    @abstractmethod
    async def get_pages_range(self, document_id: str, start: int, end: int) -> List[PageData]:
        """Get extracted data for a range of pages."""
        pass

    @abstractmethod
    async def get_tree(self, document_id: str) -> Optional[TreeNode]:
        """Get the document tree index."""
        pass

    @abstractmethod
    async def save_page_image(self, document_id: str, page_number: int, image_bytes: bytes) -> str:
        """Save a page image and return its path/identifier."""
        pass

    @abstractmethod
    async def get_page_image(self, document_id: str, page_number: int) -> Optional[bytes]:
        """Get a stored page image."""
        pass
