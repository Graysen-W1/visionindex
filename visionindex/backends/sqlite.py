# Copyright 2026 Graysen Wargo
# Licensed under the Apache License, Version 2.0

"""
VisionIndex — SQLite Storage Backend.

Default storage for local use. Zero configuration — just a file path.
Stores document indices, page data, tree structures, and page images.
"""

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from visionindex.backends.base import BaseStorage
from visionindex.datatypes import DocumentIndex, PageData, TreeNode


class SQLiteStorage(BaseStorage):
    """SQLite-based document index storage."""

    def __init__(self, db_path: str = "visionindex.db", image_dir: str = "./vi_images"):
        self.db_path = db_path
        self.image_dir = image_dir
        os.makedirs(image_dir, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Create tables if they don't exist."""
        conn = sqlite3.connect(self.db_path)
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                document_type TEXT DEFAULT 'unknown',
                total_pages INTEGER DEFAULT 0,
                tree_json TEXT,
                fingerprint TEXT,
                metadata_json TEXT DEFAULT '{}',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS pages (
                document_id TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                headings_json TEXT DEFAULT '[]',
                tables_json TEXT DEFAULT '[]',
                text_blocks_json TEXT DEFAULT '[]',
                checkboxes_json TEXT DEFAULT '[]',
                form_fields_json TEXT DEFAULT '[]',
                raw_doctags TEXT DEFAULT '',
                image_path TEXT,
                PRIMARY KEY (document_id, page_number),
                FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
            );
        """)
        conn.commit()
        conn.close()

    def _conn(self):
        return sqlite3.connect(self.db_path)

    async def save_document(self, doc: DocumentIndex) -> None:
        conn = self._conn()
        try:
            # Save document record
            tree_json = json.dumps(doc.tree.to_dict()) if doc.tree else None
            conn.execute(
                """INSERT OR REPLACE INTO documents
                   (document_id, filename, document_type, total_pages, tree_json, fingerprint, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (doc.document_id, doc.filename, doc.document_type, doc.total_pages,
                 tree_json, doc.fingerprint, json.dumps(doc.metadata)),
            )

            # Save pages
            for page in doc.pages:
                conn.execute(
                    """INSERT OR REPLACE INTO pages
                       (document_id, page_number, headings_json, tables_json, text_blocks_json,
                        checkboxes_json, form_fields_json, raw_doctags, image_path)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (doc.document_id, page.page_number,
                     json.dumps(page.headings), json.dumps(page.tables),
                     json.dumps(page.text_blocks), json.dumps(page.checkboxes),
                     json.dumps(page.form_fields), page.raw_doctags, page.image_path),
                )

            conn.commit()
        finally:
            conn.close()

    async def load_document(self, document_id: str) -> Optional[DocumentIndex]:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()

            if not row:
                return None

            tree = TreeNode.from_dict(json.loads(row[4])) if row[4] else None

            # Load pages
            page_rows = conn.execute(
                "SELECT * FROM pages WHERE document_id = ? ORDER BY page_number",
                (document_id,)
            ).fetchall()

            pages = []
            for pr in page_rows:
                pages.append(PageData(
                    page_number=pr[1],
                    headings=json.loads(pr[2]),
                    tables=json.loads(pr[3]),
                    text_blocks=json.loads(pr[4]),
                    checkboxes=json.loads(pr[5]),
                    form_fields=json.loads(pr[6]),
                    raw_doctags=pr[7],
                    image_path=pr[8],
                ))

            return DocumentIndex(
                document_id=row[0],
                filename=row[1],
                document_type=row[2],
                total_pages=row[3],
                tree=tree,
                pages=pages,
                fingerprint=row[5] or "",
                metadata=json.loads(row[6]) if row[6] else {},
            )
        finally:
            conn.close()

    async def delete_document(self, document_id: str) -> None:
        conn = self._conn()
        try:
            conn.execute("DELETE FROM pages WHERE document_id = ?", (document_id,))
            conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            conn.commit()

            # Clean up images
            doc_image_dir = os.path.join(self.image_dir, document_id)
            if os.path.exists(doc_image_dir):
                import shutil
                shutil.rmtree(doc_image_dir)
        finally:
            conn.close()

    async def list_documents(self) -> List[Dict[str, Any]]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT document_id, filename, document_type, total_pages, created_at FROM documents ORDER BY created_at DESC"
            ).fetchall()
            return [
                {"document_id": r[0], "filename": r[1], "document_type": r[2],
                 "total_pages": r[3], "created_at": r[4]}
                for r in rows
            ]
        finally:
            conn.close()

    async def get_page_data(self, document_id: str, page_number: int) -> Optional[PageData]:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT * FROM pages WHERE document_id = ? AND page_number = ?",
                (document_id, page_number)
            ).fetchone()
            if not row:
                return None
            return PageData(
                page_number=row[1],
                headings=json.loads(row[2]),
                tables=json.loads(row[3]),
                text_blocks=json.loads(row[4]),
                checkboxes=json.loads(row[5]),
                form_fields=json.loads(row[6]),
                raw_doctags=row[7],
                image_path=row[8],
            )
        finally:
            conn.close()

    async def get_pages_range(self, document_id: str, start: int, end: int) -> List[PageData]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT * FROM pages WHERE document_id = ? AND page_number >= ? AND page_number <= ? ORDER BY page_number",
                (document_id, start, end)
            ).fetchall()
            return [
                PageData(
                    page_number=r[1],
                    headings=json.loads(r[2]),
                    tables=json.loads(r[3]),
                    text_blocks=json.loads(r[4]),
                    checkboxes=json.loads(r[5]),
                    form_fields=json.loads(r[6]),
                    raw_doctags=r[7],
                    image_path=r[8],
                )
                for r in rows
            ]
        finally:
            conn.close()

    async def get_tree(self, document_id: str) -> Optional[TreeNode]:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT tree_json FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
            if row and row[0]:
                return TreeNode.from_dict(json.loads(row[0]))
            return None
        finally:
            conn.close()

    async def save_page_image(self, document_id: str, page_number: int, image_bytes: bytes) -> str:
        doc_dir = os.path.join(self.image_dir, document_id)
        os.makedirs(doc_dir, exist_ok=True)
        path = os.path.join(doc_dir, f"page_{page_number:04d}.png")
        with open(path, "wb") as f:
            f.write(image_bytes)
        return path

    async def get_page_image(self, document_id: str, page_number: int) -> Optional[bytes]:
        path = os.path.join(self.image_dir, document_id, f"page_{page_number:04d}.png")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
        return None
