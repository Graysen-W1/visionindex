#!/usr/bin/env python3
"""Quick test of VisionIndex with Granite-Docling on a real PDF."""
import asyncio
import sys
import os

# Add visionindex to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "visionindex"))

async def main():
    if len(sys.argv) < 2:
        print("Usage: python test_visionindex.py <path_to_pdf>")
        return

    pdf_path = sys.argv[1]
    print(f"Testing VisionIndex on: {pdf_path}")

    from visionindex import VisionIndex

    # Use Ollama running in Docker (accessible from backend container)
    vi = VisionIndex(
        extraction_model="ollama:ibm/granite-docling:258m",
        reasoning_model="ollama:gemma4:31b",
        storage="memory",
        ollama_base_url="http://ollama:11434",
    )

    # Override the ollama URL in config
    vi.config.ollama_base_url = "http://ollama:11434"

    print("\n=== Step 1: Ingesting document ===")
    async def progress(msg):
        print(f"  {msg}")

    doc = await vi.ingest(pdf_path, callback=progress)

    print(f"\n=== Ingestion Results ===")
    print(f"  Document ID: {doc.document_id}")
    print(f"  Type: {doc.document_type}")
    print(f"  Pages: {doc.total_pages}")
    print(f"  Pages with headings: {sum(1 for p in doc.pages if p.headings)}")
    print(f"  Pages with tables: {sum(1 for p in doc.pages if p.tables)}")
    print(f"  Total tables found: {sum(len(p.tables) for p in doc.pages)}")
    print(f"  Fingerprint: {doc.fingerprint}")

    if doc.tree:
        print(f"\n=== Document Tree ===")
        from visionindex.tree_builder import tree_to_summary
        print(tree_to_summary(doc.tree))

    # Show first 3 pages summary
    print(f"\n=== Page Details (first 5) ===")
    for page in doc.pages[:5]:
        print(f"  Page {page.page_number}:")
        if page.headings:
            print(f"    Headings: {page.headings}")
        if page.tables:
            for t in page.tables:
                print(f"    Table: {t.get('num_cols', '?')} cols × {t.get('num_rows', '?')} rows")
                if t.get('headers'):
                    print(f"    Headers: {t['headers']}")
        if page.text_blocks:
            preview = page.text_blocks[0][:100] if page.text_blocks else ""
            print(f"    Text: {preview}...")

    print(f"\n=== Done! ===")
    print(f"VisionIndex successfully processed {doc.total_pages} pages.")

if __name__ == "__main__":
    asyncio.run(main())
