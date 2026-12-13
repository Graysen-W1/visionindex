# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Tree Builder.

Builds a hierarchical document tree from structured page data.
Inspired by PageIndex (MIT, VectifyAI) but built from scratch using
Docling's structured output instead of text-based TOC detection.

The tree is built from:
  1. Section headings detected by the vision model (DocTags section_header elements)
  2. Page boundaries
  3. Heading hierarchy (level 1, 2, 3 etc.)

No LLM calls needed for tree building — it's purely structural.
"""

from typing import Dict, List, Optional

from visionindex.datatypes import PageData, TreeNode


def build_tree_from_pages(pages: List[PageData], total_pages: int) -> TreeNode:
    """
    Build a document tree from extracted page data.

    Uses section headings from the vision model to create a hierarchy.
    Each heading becomes a node with start_page and end_page.

    Args:
        pages: list of PageData with headings extracted
        total_pages: total number of pages in the document

    Returns:
        Root TreeNode with children
    """
    # Collect all headings with their page numbers
    all_headings = []
    for page in pages:
        for heading in page.headings:
            all_headings.append({
                "title": heading.strip(),
                "page": page.page_number,
                "level": _detect_heading_level(heading),
            })

    if not all_headings:
        # No headings — return flat tree with one node per page group
        return _build_flat_tree(pages, total_pages)

    # Sort by page number
    all_headings.sort(key=lambda h: h["page"])

    # Build tree from headings
    root = TreeNode(
        node_id="0000",
        title="Document",
        start_page=1,
        end_page=total_pages,
        depth=0,
    )

    # Assign end pages (each heading ends where the next one starts)
    for i, h in enumerate(all_headings):
        if i + 1 < len(all_headings):
            h["end_page"] = all_headings[i + 1]["page"] - 1
        else:
            h["end_page"] = total_pages
        h["end_page"] = max(h["end_page"], h["page"])

    # Build hierarchy based on heading levels
    node_counter = 1
    level_stack: List[TreeNode] = [root]

    for h in all_headings:
        node = TreeNode(
            node_id=str(node_counter).zfill(4),
            title=h["title"],
            start_page=h["page"],
            end_page=h["end_page"],
            depth=h["level"],
        )
        node_counter += 1

        # Find parent: walk up the stack to find a node with lower depth
        while len(level_stack) > 1 and level_stack[-1].depth >= h["level"]:
            level_stack.pop()

        parent = level_stack[-1]
        parent.children.append(node)
        level_stack.append(node)

    # Update parent end_pages to encompass children
    _update_end_pages(root)

    return root


def _detect_heading_level(heading: str) -> int:
    """
    Detect the heading level from its text.
    Looks for patterns like:
      "I. SECTION NAME" → level 1
      "A. Subsection" → level 2
      "1. Item" → level 2
      "## Heading" → based on # count
    """
    heading = heading.strip()

    # Markdown-style headings
    if heading.startswith("#"):
        level = 0
        for ch in heading:
            if ch == "#":
                level += 1
            else:
                break
        return min(level, 4)

    # Roman numeral sections (I., II., III., IV., V., etc.)
    import re
    if re.match(r'^[IVXLC]+[\.\)]\s', heading):
        return 1

    # Letter sections (A., B., C.)
    if re.match(r'^[A-Z][\.\)]\s', heading):
        return 2

    # Numbered sections
    if re.match(r'^\d+[\.\)]\s', heading):
        # Check for sub-numbering (1.1, 1.2)
        if re.match(r'^\d+\.\d+', heading):
            return 3
        return 2

    # All-caps headings are usually level 1
    if heading.isupper() and len(heading) > 5:
        return 1

    return 2  # default to level 2


def _build_flat_tree(pages: List[PageData], total_pages: int) -> TreeNode:
    """Build a flat tree when no headings are detected."""
    root = TreeNode(
        node_id="0000",
        title="Document",
        start_page=1,
        end_page=total_pages,
        depth=0,
    )

    # Group pages into sections of ~5 pages each
    group_size = 5
    node_counter = 1

    for i in range(0, total_pages, group_size):
        start = i + 1
        end = min(i + group_size, total_pages)
        node = TreeNode(
            node_id=str(node_counter).zfill(4),
            title=f"Pages {start}-{end}",
            start_page=start,
            end_page=end,
            depth=1,
        )
        root.children.append(node)
        node_counter += 1

    return root


def _update_end_pages(node: TreeNode):
    """Recursively update parent end_pages to encompass all children."""
    if node.children:
        for child in node.children:
            _update_end_pages(child)
        max_child_end = max(c.end_page for c in node.children)
        node.end_page = max(node.end_page, max_child_end)


def tree_to_summary(node: TreeNode, indent: int = 0) -> str:
    """Convert a tree to a readable summary string for LLM consumption."""
    lines = []
    prefix = "  " * indent
    page_info = f"p.{node.start_page}-{node.end_page}" if node.start_page != node.end_page else f"p.{node.start_page}"
    lines.append(f"{prefix}[{node.node_id}] {node.title} ({page_info})")
    if node.summary:
        lines.append(f"{prefix}  Summary: {node.summary[:100]}")
    for child in node.children:
        lines.append(tree_to_summary(child, indent + 1))
    return "\n".join(lines)
