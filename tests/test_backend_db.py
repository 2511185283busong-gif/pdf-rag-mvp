from __future__ import annotations

import sqlite3
import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import db  # noqa: E402


def chunk(index: int, text: str | None = "text") -> dict:
    return {
        "chunk_index": index,
        "text": text,
        "page_range": f"{index + 1}",
        "source_pages": [index + 1],
        "page_segments": [{"page": index + 1, "text": text}],
    }


class DatabaseTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = db.connect(":memory:")
        db.init_db(self.conn)

    def tearDown(self) -> None:
        self.conn.close()

    def add_document(self, sha256: str = "hash-a", created_at: str = "2026-12-05T10:00:00") -> int:
        return db.create_document(self.conn, "lecture.pdf", sha256, created_at)

    def add_ready_document(self, chunk_count: int = 2, sha256: str = "hash-a") -> int:
        document_id = self.add_document(sha256)
        chunks = [chunk(index, f"text {index}") for index in range(chunk_count)]
        vectors = np.arange(chunk_count * 3, dtype=np.float32).reshape(chunk_count, 3)
        db.save_chunks(self.conn, document_id, chunks, vectors, 10, 1, "e5")
        return document_id


class ConnectionTests(DatabaseTestCase):
    def test_foreign_keys_are_enforced(self) -> None:
        self.assertEqual(self.conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)

    def test_rows_can_be_read_by_column_name(self) -> None:
        self.assertIs(self.conn.row_factory, sqlite3.Row)

    def test_init_db_can_run_twice(self) -> None:
        db.init_db(self.conn)


class DocumentTests(DatabaseTestCase):
    def test_new_document_starts_processing(self) -> None:
        document_id = self.add_document()

        document = db.get_document(self.conn, document_id)

        self.assertEqual(document["status"], "processing")
        self.assertEqual(document["file_name"], "lecture.pdf")
        self.assertEqual(document["chunk_count"], 0)

    def test_document_is_found_by_hash(self) -> None:
        document_id = self.add_document("hash-a")

        self.assertEqual(db.find_document_by_sha256(self.conn, "hash-a")["id"], document_id)
        self.assertIsNone(db.find_document_by_sha256(self.conn, "hash-b"))

    def test_the_same_file_cannot_be_stored_twice(self) -> None:
        self.add_document("hash-a")

        with self.assertRaises(sqlite3.IntegrityError):
            self.add_document("hash-a")

    def test_unknown_document_is_none(self) -> None:
        self.assertIsNone(db.get_document(self.conn, 999))

    def test_failure_is_recorded(self) -> None:
        document_id = self.add_document()

        db.mark_failed(self.conn, document_id, "parse error")

        document = db.get_document(self.conn, document_id)
        self.assertEqual((document["status"], document["error"]), ("failed", "parse error"))

    def test_startup_fails_only_unfinished_documents(self) -> None:
        processing = self.add_document("hash-a")
        ready = self.add_ready_document(sha256="hash-b")

        self.assertEqual(db.fail_unfinished(self.conn), 1)
        self.assertEqual(db.get_document(self.conn, processing)["status"], "failed")
        self.assertEqual(db.get_document(self.conn, ready)["status"], "ready")


class RestartTests(DatabaseTestCase):
    def test_a_failed_document_restarts_without_its_old_results(self) -> None:
        document_id = self.add_ready_document(chunk_count=2)
        db.mark_failed(self.conn, document_id, "parse error")

        self.assertTrue(db.restart_failed(self.conn, document_id))

        document = db.get_document(self.conn, document_id)
        self.assertEqual((document["status"], document["error"]), ("processing", None))
        self.assertEqual(document["chunk_count"], 0)
        self.assertIsNone(document["embedding_model"])

    def test_only_failed_documents_restart(self) -> None:
        processing = self.add_document("hash-a")
        ready = self.add_ready_document(sha256="hash-b")

        self.assertFalse(db.restart_failed(self.conn, processing))
        self.assertFalse(db.restart_failed(self.conn, ready))
        self.assertEqual(db.get_document(self.conn, ready)["chunk_count"], 2)

    def test_a_failed_document_restarts_only_once(self) -> None:
        document_id = self.add_document()
        db.mark_failed(self.conn, document_id, "parse error")

        self.assertTrue(db.restart_failed(self.conn, document_id))
        # A second retry arriving at the same time finds it processing already.
        self.assertFalse(db.restart_failed(self.conn, document_id))


class ChunkTests(DatabaseTestCase):
    def test_saved_chunks_load_back_in_order(self) -> None:
        document_id = self.add_ready_document(chunk_count=3)

        chunks, vectors = db.load_chunks(self.conn, document_id)

        self.assertEqual([item["text"] for item in chunks], ["text 0", "text 1", "text 2"])
        self.assertEqual(chunks[1]["chunk_id"], f"doc{document_id}_chunk_0001")
        self.assertEqual(chunks[1]["source_pages"], [2])
        self.assertEqual(chunks[1]["page_segments"], [{"page": 2, "text": "text 1"}])
        np.testing.assert_array_equal(vectors, np.arange(9, dtype=np.float32).reshape(3, 3))

    def test_saving_marks_the_document_ready(self) -> None:
        document_id = self.add_ready_document(chunk_count=2)

        document = db.get_document(self.conn, document_id)

        self.assertEqual(document["status"], "ready")
        self.assertEqual(document["chunk_count"], 2)
        self.assertEqual((document["page_count"], document["ocr_pages"]), (10, 1))
        self.assertEqual(document["embedding_model"], "e5")

    def test_vector_count_must_match(self) -> None:
        document_id = self.add_document()

        with self.assertRaises(ValueError):
            db.save_chunks(self.conn, document_id, [chunk(0)], np.zeros((2, 3)), 1, 0, "e5")

    def test_a_failed_save_stores_nothing(self) -> None:
        document_id = self.add_document()
        chunks = [chunk(0), chunk(1, text=None)]  # The second insert breaks NOT NULL.

        with self.assertRaises(sqlite3.IntegrityError):
            db.save_chunks(self.conn, document_id, chunks, np.zeros((2, 3)), 1, 0, "e5")

        document = db.get_document(self.conn, document_id)
        self.assertEqual(document["chunk_count"], 0)
        self.assertEqual(document["status"], "processing")


class ListTests(DatabaseTestCase):
    def test_list_includes_documents_without_chunks_newest_first(self) -> None:
        older = self.add_ready_document(sha256="hash-a")
        newer = self.add_document("hash-b", created_at="2026-12-05T11:00:00")

        documents = db.list_documents(self.conn)

        self.assertEqual([item["id"] for item in documents], [newer, older])
        self.assertEqual([item["chunk_count"] for item in documents], [0, 2])

    def test_list_uses_one_query_however_many_documents(self) -> None:
        for index in range(5):
            self.add_ready_document(sha256=f"hash-{index}")
        statements: list[str] = []
        self.conn.set_trace_callback(statements.append)

        db.list_documents(self.conn)

        selects = [sql for sql in statements if sql.lstrip().upper().startswith("SELECT")]
        self.assertEqual(len(selects), 1, selects)


class DeleteTests(DatabaseTestCase):
    def test_deleting_a_document_deletes_its_chunks(self) -> None:
        document_id = self.add_ready_document()

        self.assertTrue(db.delete_document(self.conn, document_id))

        self.assertIsNone(db.get_document(self.conn, document_id))
        count = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        self.assertEqual(count, 0)

    def test_deleting_an_unknown_document_returns_false(self) -> None:
        self.assertFalse(db.delete_document(self.conn, 999))


if __name__ == "__main__":
    unittest.main()
