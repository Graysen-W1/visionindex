#!/usr/bin/env python3
# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — Basic Usage Example

Demonstrates the full pipeline:
  1. Ingest a PDF document
  2. View the document tree
  3. Query for specific information
  4. View extracted tables

Prerequisites:
  - Ollama running locally
  - Models pulled: ollama pull ibm/granite-docling:258m && ollama pull gemma4:31b
  - pip install visionindex[all]
"""

import asyncio
import sys

async def main():
    from visionindex import VisionIndex

    if len(sys.argv) < 2:
        print("Usage: python basic_usage.py <path_to_pdf>")
        print("Example: python basic_usage.py affidavit.pdf")
        return

    pdf_path = sys.argv[1]

    # Initialize VisionIndex with Ollama models
    print("Initializing VisionIndex...")
    vi = VisionIndex(
        extraction_model="ollama:ibm/granite-docling:258m",
        reasoning_model="ollama:gemma4:31b",
        storage="memory",  # in-memory for demo (use sqlite:///docs.db for persistence)
    )

    # Ingest the document
    print(f"\nIngesting: {pdf_path}")
    async def progress(msg):
        print(f"  → {msg}")

    doc = await vi.ingest(pdf_path, callback=progress)

    print(f"\nDocument indexed!")
    print(f"  ID: {doc.document_id}")
    print(f"  Type: {doc.document_type}")
    print(f"  Pages: {doc.total_pages}")
    print(f"  Fingerprint: {doc.fingerprint}")

    # View the tree
    print(f"\nDocument Tree:")
    if doc.tree:
        _print_tree(doc.tree, indent=0)

    # Interactive query loop
    print("\n" + "=" * 60)
    print("VisionIndex Query Mode")
    print("Type a question, or 'quit' to exit.")
    print("=" * 60)

    while True:
        query = input("\nQuery: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break

        result = await vi.query(doc.document_id, query)
        print(f"\n{result.content}")
        if result.pages_used:
            print(f"\n  Pages used: {result.pages_used}")


def _print_tree(node, indent=0):
    """Pretty-print a document tree."""
    prefix = "  " * indent
    pages = f"p.{node.start_page}-{node.end_page}" if node.start_page != node.end_page else f"p.{node.start_page}"
    print(f"{prefix}[{node.node_id}] {node.title} ({pages})")
    for child in node.children:
        _print_tree(child, indent + 1)


if __name__ == "__main__":
    asyncio.run(main())
