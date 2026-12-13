# VisionIndex 👁️‍🗨️

### Tree-based document retrieval powered by vision models

> [!WARNING]
> **Experimental prototype. Further testing is needed.**
> VisionIndex was built as an experiment and has only been tried on a small number of documents. It has not been benchmarked, it has no unit tests, and parts of the API described below are not implemented yet. Do not rely on it for anything important without your own testing. Expect rough edges and breaking changes.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-green.svg)](https://python.org)
![Status: experimental](https://img.shields.io/badge/status-experimental-orange.svg)

Traditional RAG uses text extraction + vector similarity.
**VisionIndex uses vision models + tree navigation.**

## Why?

- Text extraction **destroys table structure**, which leads to LLM hallucinations
- Vector similarity is not the same as document relevance, so the wrong chunks get retrieved
- Vision models **read documents like humans**, so tables, checkboxes and forms are preserved

## How It Works

```
1. INGEST: Vision layout model reads each page -> structured output (text, tables, checkboxes, headings)
2. INDEX:  Tree built from the detected headings -> instant navigation, no LLM calls
3. QUERY:  LLM navigates the tree -> reads only the relevant pages' stored structure -> answers with page citations
```

## Project Status

**What has been tried**

- Extraction through docling-serve (GPU), local Docling, and Granite-Docling via Ollama
- Reading-order sorting by bounding box and grouping checkboxes with their questions
- The heading-based tree builder and LLM tree navigation
- End-to-end runs on a single 64-page, form-heavy document (affidavit / fact-sheet style)

**Not done yet**

- **No unit tests.** The `test_*.py` scripts are manual integration checks that need a PDF and running models.
- **No benchmark.** Accuracy has not been measured on a standard dataset or compared head to head with other tools.
- **PostgreSQL storage is not implemented.** It is referenced in the code, but only SQLite and in-memory storage exist.
- **Only an Ollama model adapter exists.** HuggingFace, vLLM and OpenAI-compatible adapters are planned.
- **One document-type handler** (affidavits / fact sheets). Contracts, depositions and other types are not written.
- **Not on PyPI.**
- English only; handwritten pages are not handled well.

## Quick Start

```python
from visionindex import VisionIndex

# Initialize (requires Ollama running locally)
vi = VisionIndex(
    extraction_model="ollama:ibm/granite-docling:258m",
    reasoning_model="ollama:gemma4:31b",
)

# Ingest a document
doc = await vi.ingest("affidavit.pdf")

# Query (reads the stored structure)
result = await vi.query(doc.document_id, "What is the employment history?")
print(result.content)
```

## Features

- **Vision-first**: reads documents visually, so table columns are not lost
- **Tree navigation**: finds the right section by reasoning, not similarity matching
- **Hallucination check**: cross-references extracted fields against the source text
- **Model adapters**: Ollama today; HuggingFace, vLLM and OpenAI-compatible APIs planned
- **Storage**: SQLite (default) and in-memory today; PostgreSQL planned
- **100% local**: no data leaves your machine and no API keys are needed
- **Document-type handlers**: affidavit / fact-sheet forms today; more types planned

## Early Observations (not a benchmark)

From one run on a single 64-page form-heavy document, using docling-serve on a GPU:

| Observation | Result |
|---|---|
| Extraction time (GPU) | ~12 seconds (~50 seconds on CPU) |
| Tables detected and kept as structured data | 19 |
| Checkboxes grouped with their questions | 437 |
| Headings detected / tree nodes built | 37 / 38 (no LLM calls) |

These are counts from one document, not accuracy measurements. Results on other documents may be very different.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) running locally
- Models pulled: `ollama pull ibm/granite-docling:258m` and `ollama pull gemma4:31b`
- Optional: [docling-serve](https://github.com/docling-project/docling-serve) for faster GPU extraction

## Installation

VisionIndex is not on PyPI yet. Install from source:

```bash
git clone https://github.com/Graysen-W1/visionindex.git
cd visionindex
pip install -e ".[docling,sqlite]"
```

## License

Apache License 2.0. See [NOTICE](NOTICE) for third-party attributions.

## Built With

- [Granite-Docling](https://huggingface.co/ibm-granite/granite-docling-258M) (Apache 2.0): vision extraction
- [PageIndex](https://github.com/VectifyAI/PageIndex) (MIT): tree navigation concepts
- [Gemma 4](https://deepmind.google/models/gemma/gemma-4/) (Apache 2.0): reasoning model
- [Docling](https://github.com/docling-project/docling) (MIT): document processing
