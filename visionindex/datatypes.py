# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Core data types.

These types define the structured data that flows through the pipeline:
  Page → DocTags → TreeNode → QueryResult
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class PageData:
    """Extracted data for a single document page."""
    page_number: int
    headings: List[str] = field(default_factory=list)
    tables: List[Dict[str, Any]] = field(default_factory=list)  # [{headers: [], rows: [[]]}]
    text_blocks: List[str] = field(default_factory=list)
    checkboxes: List[Dict[str, Any]] = field(default_factory=list)  # [{label: str, checked: bool}]
    form_fields: List[Dict[str, str]] = field(default_factory=list)  # [{label: str, value: str}]
    raw_doctags: str = ""  # original DocTags output for debugging
    image_path: Optional[str] = None  # path to stored page image


@dataclass
class TreeNode:
    """A node in the document tree hierarchy."""
    node_id: str
    title: str
    start_page: int
    end_page: int
    summary: str = ""
    children: List["TreeNode"] = field(default_factory=list)
    depth: int = 0
    page_data: Optional[List[PageData]] = None  # populated at query time

    def page_range(self) -> range:
        return range(self.start_page, self.end_page + 1)

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "title": self.title,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "summary": self.summary,
            "depth": self.depth,
            "children": [c.to_dict() for c in self.children],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TreeNode":
        children = [cls.from_dict(c) for c in data.get("children", [])]
        return cls(
            node_id=data["node_id"],
            title=data["title"],
            start_page=data["start_page"],
            end_page=data["end_page"],
            summary=data.get("summary", ""),
            depth=data.get("depth", 0),
            children=children,
        )


@dataclass
class DocumentIndex:
    """Complete index for a single document."""
    document_id: str
    filename: str
    document_type: str = "unknown"  # affidavit, contract, deposition, etc.
    total_pages: int = 0
    tree: Optional[TreeNode] = None
    pages: List[PageData] = field(default_factory=list)
    fingerprint: str = ""  # ~20 token summary for Level 0 selection
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryResult:
    """Result from a VisionIndex query."""
    content: str  # formatted response (markdown table, text, etc.)
    json_data: List[Dict[str, Any]] = field(default_factory=list)  # structured extraction
    pages_used: List[int] = field(default_factory=list)  # which pages contributed
    table: str = ""  # markdown table if applicable
    verified: bool = False  # whether hallucination check passed
    tool_used: str = ""  # which extraction method was used
    metadata: Dict[str, Any] = field(default_factory=dict)
