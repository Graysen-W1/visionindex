#!/usr/bin/env python3
"""Test Docling STANDARD pipeline (with TableFormer) vs VLM pipeline.
This is the pipeline we HAVEN'T tested yet — it has dedicated table detection."""
import sys
import json
import time

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_standard_pipeline.py <path_to_pdf>")
        return

    pdf_path = sys.argv[1]
    print(f"Testing Docling STANDARD pipeline on: {pdf_path}")
    print("This uses TableFormer for table detection (97.9% accuracy)")
    print()

    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter, PdfFormatOption

    # Try GPU-accelerated threaded pipeline first
    try:
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            TableFormerMode,
        )
        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions

        print("Configuring GPU-accelerated pipeline with TableFormer FAST...")
        pipeline_options = PdfPipelineOptions()
        pipeline_options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CUDA)
        pipeline_options.table_structure_options.mode = TableFormerMode.FAST

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                ),
            }
        )
    except ImportError as e:
        print(f"GPU pipeline not available ({e}), using default...")
        converter = DocumentConverter()

    print("Starting conversion...")
    start = time.time()
    result = converter.convert(pdf_path)
    elapsed = time.time() - start
    doc = result.document

    print(f"\n{'='*60}")
    print(f"RESULTS (elapsed: {elapsed:.1f}s)")
    print(f"{'='*60}")

    # Export dict
    d = doc.export_to_dict()

    texts = d.get("texts", [])
    tables = d.get("tables", [])

    print(f"Total text items: {len(texts)}")
    print(f"Total tables: {len(tables)}")

    # Count text types
    labels = {}
    for t in texts:
        label = t.get("label", "unknown")
        labels[label] = labels.get(label, 0) + 1
    print(f"Text labels: {labels}")

    # Show tables
    if tables:
        print(f"\n--- TABLES FOUND ---")
        for i, table in enumerate(tables):
            data = table.get("data", {})
            grid = data.get("grid", [])
            prov = table.get("prov", [{}])
            page = prov[0].get("page_no", "?") if prov else "?"
            num_rows = len(grid)
            num_cols = len(grid[0]) if grid else 0
            print(f"\nTable {i+1} (page {page}): {num_rows} rows × {num_cols} cols")
            # Print first 3 rows
            for row_idx, row in enumerate(grid[:5]):
                cells = []
                for cell in row:
                    text = cell.get("text", "") if isinstance(cell, dict) else str(cell)
                    cells.append(text[:30])
                print(f"  Row {row_idx}: {cells}")
            if num_rows > 5:
                print(f"  ... ({num_rows - 5} more rows)")
    else:
        print("\nNO TABLES FOUND")

    # Show markdown preview
    md = doc.export_to_markdown()
    pipe_count = md.count("|")
    table_sep_count = md.count("|---|")
    print(f"\nMarkdown: {len(md)} chars, {pipe_count} pipe chars, {table_sep_count} table separators")

    # Show first table in markdown if found
    if table_sep_count > 0:
        lines = md.split("\n")
        in_table = False
        table_lines = 0
        for line in lines:
            if "|---|" in line:
                in_table = True
                table_lines = 0
            if in_table and "|" in line:
                print(f"  {line[:120]}")
                table_lines += 1
                if table_lines > 8:
                    print("  ...")
                    break
            elif in_table and "|" not in line:
                break

    # Show first few headings
    print(f"\n--- HEADINGS ---")
    for t in texts:
        if "header" in t.get("label", ""):
            prov = t.get("prov", [{}])
            page = prov[0].get("page_no", "?") if prov else "?"
            print(f"  [{page}] {t.get('text', '')[:80]}")

    print(f"\n{'='*60}")
    print(f"Done in {elapsed:.1f}s. Tables found: {len(tables)}")

if __name__ == "__main__":
    main()
