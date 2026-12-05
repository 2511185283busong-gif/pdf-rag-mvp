"""SQLite storage for uploaded documents, their chunks and chunk vectors."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id              INTEGER PRIMARY KEY,
    file_name       TEXT    NOT NULL,
    sha256          TEXT    NOT NULL UNIQUE,
    status          TEXT    NOT NULL CHECK (status IN ('processing', 'ready', 'failed')),
    error           TEXT,
    page_count      INTEGER,
    ocr_pages       INTEGER,
    embedding_model TEXT,
    created_at      TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id            INTEGER PRIMARY KEY,
    document_id   INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index   INTEGER NOT NULL,
    text          TEXT    NOT NULL,
    page_range    TEXT,
    source_pages  TEXT    NOT NULL,
    page_segments TEXT    NOT NULL,
    embedding     BLOB    NOT NULL,
    UNIQUE (document_id, chunk_index)
);
"""

# Documents with their chunk counts. LEFT JOIN keeps documents that have no
# chunks yet, and one grouped query avoids a count query per document (N+1).
DOCUMENTS_WITH_COUNTS = """
SELECT d.*, COUNT(c.id) AS chunk_count
FROM documents AS d
LEFT JOIN chunks AS c ON c.document_id = d.id
"""


def vector_to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def connect(path: str | Path) -> sqlite3.Connection:
    """Open the database so foreign keys are enforced and rows read by column name."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    # SQLite ignores foreign keys, and so ON DELETE CASCADE, unless each connection enables them.
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create the tables if they do not exist yet."""
    conn.executescript(SCHEMA)


def create_document(conn: sqlite3.Connection, file_name: str, sha256: str, created_at: str) -> int:
    """Insert a document in 'processing' state and return its id."""
    with conn:
        cursor = conn.execute(
            "INSERT INTO documents (file_name, sha256, status, created_at) "
            "VALUES (?, ?, 'processing', ?)",
            (file_name, sha256, created_at),
        )
    return cursor.lastrowid


def find_document_by_sha256(conn: sqlite3.Connection, sha256: str) -> sqlite3.Row | None:
    """Return the document with this file hash, or None."""
    return conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()


def get_document(conn: sqlite3.Connection, document_id: int) -> dict[str, Any] | None:
    """Return one document with every column plus chunk_count, or None if it does not exist."""
    row = conn.execute(
        DOCUMENTS_WITH_COUNTS + "WHERE d.id = ? GROUP BY d.id",
        (document_id,),
    ).fetchone()
    return dict(row) if row else None


def list_documents(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return every document, newest first, with its chunk_count, in a single query."""
    rows = conn.execute(
        DOCUMENTS_WITH_COUNTS + "GROUP BY d.id ORDER BY d.created_at DESC, d.id DESC"
    ).fetchall()
    return [dict(row) for row in rows]


def save_chunks(
    conn: sqlite3.Connection,
    document_id: int,
    chunks: list[dict[str, Any]],
    vectors: np.ndarray,
    page_count: int,
    ocr_pages: int,
    embedding_model: str,
) -> None:
    """Store all chunks and their vectors, then mark the document ready, in one transaction.

    If any insert fails, nothing is stored and the document keeps its status.
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"Got {len(vectors)} vectors for {len(chunks)} chunks.")

    rows = [
        (
            document_id,
            chunk["chunk_index"],
            chunk["text"],
            chunk.get("page_range"),
            json.dumps(chunk["source_pages"]),
            json.dumps(chunk["page_segments"], ensure_ascii=False),
            vector_to_blob(vector),
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    # The with block commits on success and rolls everything back on an exception.
    with conn:
        conn.executemany(
            "INSERT INTO chunks "
            "(document_id, chunk_index, text, page_range, source_pages, page_segments, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.execute(
            "UPDATE documents "
            "SET status = 'ready', page_count = ?, ocr_pages = ?, embedding_model = ? "
            "WHERE id = ?",
            (page_count, ocr_pages, embedding_model, document_id),
        )


def mark_failed(conn: sqlite3.Connection, document_id: int, error: str) -> None:
    """Set the document to 'failed' and record why."""
    with conn:
        conn.execute(
            "UPDATE documents SET status = 'failed', error = ? WHERE id = ?",
            (error, document_id),
        )


def restart_failed(conn: sqlite3.Connection, document_id: int) -> bool:
    """Set a failed document back to processing, so it can be processed again.

    Returns False if the document is not failed. Checking the status in the UPDATE
    itself means that of two parallel retries, only one restarts the document.
    """
    with conn:
        cursor = conn.execute(
            "UPDATE documents "
            "SET status = 'processing', error = NULL, page_count = NULL, "
            "ocr_pages = NULL, embedding_model = NULL "
            "WHERE id = ? AND status = 'failed'",
            (document_id,),
        )
        if cursor.rowcount:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
    return cursor.rowcount > 0


def fail_unfinished(conn: sqlite3.Connection) -> int:
    """Mark documents still 'processing' as failed and return how many there were.

    Run at startup: their background tasks died with the previous process.
    """
    with conn:
        cursor = conn.execute(
            "UPDATE documents SET status = 'failed', error = ? WHERE status = 'processing'",
            ("Processing stopped when the server restarted.",),
        )
    return cursor.rowcount


def load_chunks(conn: sqlite3.Connection, document_id: int) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Return the document's chunks in order and a matrix with one vector per row.

    Each chunk has the keys scripts/ expects: chunk_id, chunk_index, text, page_range,
    source_pages and page_segments.
    """
    rows = conn.execute(
        "SELECT chunk_index, text, page_range, source_pages, page_segments, embedding "
        "FROM chunks WHERE document_id = ? ORDER BY chunk_index",
        (document_id,),
    ).fetchall()

    chunks = [
        {
            "chunk_id": f"doc{document_id}_chunk_{row['chunk_index']:04d}",
            "chunk_index": row["chunk_index"],
            "text": row["text"],
            "page_range": row["page_range"],
            "source_pages": json.loads(row["source_pages"]),
            "page_segments": json.loads(row["page_segments"]),
        }
        for row in rows
    ]
    if not rows:
        return chunks, np.zeros((0, 0), dtype=np.float32)
    return chunks, np.stack([blob_to_vector(row["embedding"]) for row in rows])


def delete_document(conn: sqlite3.Connection, document_id: int) -> bool:
    """Delete the document and, through the foreign key, its chunks. Return False if it did not exist."""
    with conn:
        cursor = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    return cursor.rowcount > 0
