#!/usr/bin/env python3
"""Test the hybrid pipeline: Docling standard (TableFormer) extraction.

Runs the standard pipeline through VisionIndex's extractor and shows
what gets stored — text, headings, tables, checkboxes per page.
"""
import sys
import time
import json


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_hybrid_pipeline.py <path_to_pdf>")
        return

    pdf_path = sys.argv[1]
    print(f"Testing VisionIndex hybrid pipeline on: {pdf_path}")
    print()

    from visionindex.extractor import extract_document_standard
    from visionindex.tree_builder import build_tree_from_pages, tree_to_summary

    # Step 1: Standard pipeline extraction
    print("=" * 60)
    print("STEP 1: Docling Standard Pipeline + TableFormer")
    print("=" * 60)

    start = time.time()
    pages, raw_dict = extract_document_standard(pdf_path, use_gpu=True)
    extract_time = time.time() - start

    print(f"\nExtraction time: {extract_time:.1f}s")
    print(f"Pages extracted: {len(pages)}")

    total_tables = sum(len(p.tables) for p in pages)
    total_checkboxes = sum(len(p.checkboxes) for p in pages)
    total_headings = sum(len(p.headings) for p in pages)
    total_text = sum(len(p.text_blocks) for p in pages)

    print(f"Total headings: {total_headings}")
    print(f"Total text blocks: {total_text}")
    print(f"Total tables: {total_tables}")
    print(f"Total checkboxes: {total_checkboxes}")

    # Step 2: Show tables
    if total_tables > 0:
        print(f"\n{'='*60}")
        print("TABLES FOUND")
        print(f"{'='*60}")
        for page in pages:
            for i, table in enumerate(page.tables):
                headers = table.get("headers", [])
                rows = table.get("rows", [])
                print(f"\n  Page {page.page_number}, Table {i+1}: "
                      f"{len(headers)} cols × {len(rows)} rows")
                if headers:
                    print(f"  Headers: {[h[:25] for h in headers]}")
                for row in rows[:3]:
                    print(f"  Row: {[c[:25] for c in row]}")
                if len(rows) > 3:
                    print(f"  ... ({len(rows) - 3} more rows)")

    # Step 3: Show checkboxes
    if total_checkboxes > 0:
        print(f"\n{'='*60}")
        print("CHECKBOXES (first 20)")
        print(f"{'='*60}")
        count = 0
        for page in pages:
            for cb in page.checkboxes:
                mark = "[x]" if cb.get("checked") else "[ ]"
                print(f"  p.{page.page_number}: {mark} {cb.get('label', '')[:80]}")
                count += 1
                if count >= 20:
                    remaining = total_checkboxes - 20
                    if remaining > 0:
                        print(f"  ... ({remaining} more)")
                    break
            if count >= 20:
                break

    # Step 4: Build tree
    print(f"\n{'='*60}")
    print("STEP 2: Tree Building")
    print(f"{'='*60}")

    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(pdf_path)
    total_pdf_pages = len(pdf)

    start = time.time()
    tree = build_tree_from_pages(pages, total_pdf_pages)
    tree_time = time.time() - start

    print(f"Tree built in {tree_time:.2f}s")
    print(f"\nTree structure:")
    print(tree_to_summary(tree))

    # Step 5: Summary
    print(f"\n{'='*60}")
    print("PIPELINE SUMMARY")
    print(f"{'='*60}")
    print(f"  Extraction: {extract_time:.1f}s")
    print(f"  Tree build: {tree_time:.2f}s")
    print(f"  Total:      {extract_time + tree_time:.1f}s")
    print()
    print(f"  Pages:      {len(pages)}")
    print(f"  Headings:   {total_headings}")
    print(f"  Tables:     {total_tables}")
    print(f"  Checkboxes: {total_checkboxes}")
    print(f"  Text blocks:{total_text}")
    print()

    if total_tables > 0:
        print("  STATUS: Tables detected — standard pipeline is working!")
    else:
        print("  STATUS: No tables found — may need VLM fallback for this doc")


if __name__ == "__main__":
    main()
