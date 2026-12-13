# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Base Document Type Handler.

Each handler provides document-type-specific knowledge:
  - Which sections to expect
  - What extraction prompts to use per section
  - How to format output tables
  - How to verify extracted data

Users can create custom handlers by subclassing BaseDocTypeHandler.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class SectionConfig:
    """Configuration for extracting a specific section type."""

    def __init__(
        self,
        name: str,
        keywords: List[str],
        extraction_prompt: str,
        table_header: str,
        table_separator: str,
        fields: List[str],
        node_hint: str = "",
    ):
        self.name = name
        self.keywords = keywords
        self.extraction_prompt = extraction_prompt
        self.table_header = table_header
        self.table_separator = table_separator
        self.fields = fields
        self.node_hint = node_hint or f"Select sections about {name}"

    def format_row(self, item: dict, page_num: int) -> str:
        """Format an extracted item as a markdown table row."""
        cells = [str(item.get(f, "-")) for f in self.fields]
        cells.append(f"p.{page_num}")
        return "| " + " | ".join(cells) + " |"


class BaseDocTypeHandler(ABC):
    """
    Base class for document type handlers.

    Subclass this to add support for new document types.
    Each handler knows the structure of its document type and
    provides optimized extraction for each section.
    """

    @property
    @abstractmethod
    def doc_type(self) -> str:
        """Return the document type identifier (e.g., 'affidavit')."""
        pass

    @property
    @abstractmethod
    def sections(self) -> Dict[str, SectionConfig]:
        """Return all section configurations for this document type."""
        pass

    def detect_section(self, query: str) -> str:
        """Detect which section to extract based on the query."""
        query_lower = query.lower()
        for section_name, config in self.sections.items():
            for keyword in config.keywords:
                if keyword in query_lower:
                    return section_name
        return "general"

    def get_section_config(self, section_name: str) -> Optional[SectionConfig]:
        """Get configuration for a specific section."""
        return self.sections.get(section_name)

    def get_node_hint(self, section_name: str) -> str:
        """Get the PageIndex node selection hint for a section."""
        config = self.sections.get(section_name)
        return config.node_hint if config else "Select all relevant sections"
