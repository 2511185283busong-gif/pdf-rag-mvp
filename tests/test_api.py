from __future__ import annotations

import os
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import db  # noqa: E402
from backend.main import Settings, create_app  # noqa: E402
from backend.pipeline import DeepSeekConfig, DeepSeekError, DeepSeekTimeout, Models  # noqa: E402
from pdf_fixture import EMPTY_PDF, FRUIT_PDF  # noqa: E402


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def vector(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0] if "apple" in text.lower() else [0.0, 1.0], dtype=np.float32)

    def encode(self, texts: object, **kwargs: object) -> np.ndarray:
        self.calls.append(texts)
        if isinstance(texts, str):
            return self.vector(texts)
        return np.stack([self.vector(text) for text in texts])


class FakeReranker:
    def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
        return [3.0 if "apple" in query.lower() and "apple" in text.lower() else -1.0 for query, text in pairs]


def deepseek_reply(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 42}}


class ApiTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.settings = Settings(
            db_path=str(Path(self.directory.name) / "rag.db"),
            max_upload_bytes=20_000,
            allow_model_download=False,
            env_file=Path(self.directory.name) / ".env",
        )
        self.embedder = FakeEmbedder()
        self.models = Models(self.embedder, FakeReranker(), "fake-embedder", "fake-reranker")

    def client(self, api_key: str = "test-key") -> TestClient:
        deepseek = DeepSeekConfig(api_key, "https://example.test", "test-model")
        client = TestClient(create_app(self.settings, self.models, deepseek))
        client.__enter__()  # Runs the startup code.
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def upload(self, client: TestClient, data: bytes = FRUIT_PDF, name: str = "fruit.pdf"):
        return client.post("/documents", files={"file": (name, data, "application/pdf")})

    def add_processing_document(self) -> int:
        with closing(db.connect(self.settings.db_path)) as conn:
            db.init_db(conn)
            return db.create_document(conn, "slow.pdf", "hash-slow", "2026-12-05T10:00:00")


class SettingsTests(unittest.TestCase):
    def test_settings_are_read_from_the_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "RAG_DB_PATH=/tmp/from-file.db\nRAG_MAX_UPLOAD_MB=5\nRAG_ALLOW_MODEL_DOWNLOAD=1\n"
            )
            # A variable set in the environment wins over the file.
            with patch.dict(os.environ, {"RAG_MAX_UPLOAD_MB": "7"}, clear=True):
                settings = Settings.from_env(env_file)

        self.assertEqual(settings.db_path, "/tmp/from-file.db")
        self.assertEqual(settings.max_upload_bytes, 7 * 1024 * 1024)
        self.assertTrue(settings.allow_model_download)
        self.assertEqual(settings.env_file, env_file)

    def test_defaults_apply_without_an_env_file(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings.from_env(Path("/nonexistent/.env"))

        self.assertEqual(settings, Settings(env_file=Path("/nonexistent/.env")))


class UploadTests(ApiTestCase):
    def test_upload_is_accepted_then_processed_in_the_background(self) -> None:
        client = self.client()

        response = self.upload(client)

        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json()["status"], "processing")
        # TestClient runs background tasks before returning, so processing is done.
        document = client.get(f"/documents/{response.json()['id']}").json()
        self.assertEqual(document["status"], "ready")
        self.assertEqual(document["page_count"], 2)
        self.assertGreaterEqual(document["chunk_count"], 1)

    def test_the_same_file_returns_the_existing_document(self) -> None:
        client = self.client()
        first = self.upload(client).json()

        second = self.upload(client, name="copy.pdf")

        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.json(), {**first, "status": "ready"})

    def test_uploading_a_failed_file_again_retries_it(self) -> None:
        client = self.client()
        with patch("backend.pipeline.encode_passages", side_effect=RuntimeError("out of memory")):
            first = self.upload(client).json()
        self.assertEqual(client.get(f"/documents/{first['id']}").json()["status"], "failed")

        second = self.upload(client)

        self.assertEqual(second.status_code, 202)
        self.assertEqual(second.json(), {**first, "status": "processing"})
        document = client.get(f"/documents/{first['id']}").json()
        self.assertEqual((document["status"], document["error"]), ("ready", None))

    def test_a_file_without_the_pdf_header_is_rejected(self) -> None:
        response = self.upload(self.client(), data=b"hello", name="fake.pdf")

        self.assertEqual(response.status_code, 415)

    def test_a_file_over_the_limit_is_rejected(self) -> None:
        response = self.upload(self.client(), data=FRUIT_PDF + b"%" * 20_000)

        self.assertEqual(response.status_code, 413)

    def test_a_request_without_a_file_is_invalid(self) -> None:
        self.assertEqual(self.client().post("/documents").status_code, 422)

    def test_a_pdf_without_text_fails_with_a_reason(self) -> None:
        client = self.client()

        document_id = self.upload(client, data=EMPTY_PDF).json()["id"]

        document = client.get(f"/documents/{document_id}").json()
        self.assertEqual(document["status"], "failed")
        self.assertIn("OCR", document["error"])

    def test_the_path_is_dropped_from_the_file_name(self) -> None:
        response = self.upload(self.client(), name="../../etc/fruit.pdf")

        self.assertEqual(response.json()["file_name"], "fruit.pdf")


class DocumentTests(ApiTestCase):
    def test_documents_are_listed(self) -> None:
        client = self.client()
        self.upload(client)
        self.upload(client, data=EMPTY_PDF)

        documents = client.get("/documents").json()

        self.assertEqual(sorted(item["status"] for item in documents), ["failed", "ready"])

    def test_unknown_document_is_not_found(self) -> None:
        self.assertEqual(self.client().get("/documents/999").status_code, 404)

    def test_startup_fails_documents_left_processing(self) -> None:
        document_id = self.add_processing_document()

        document = self.client().get(f"/documents/{document_id}").json()

        self.assertEqual(document["status"], "failed")

    def test_health_names_the_loaded_models(self) -> None:
        response = self.client().get("/health")

        self.assertEqual(response.json()["embedding_model"], "fake-embedder")


class QuestionTests(ApiTestCase):
    def ready_document(self, client: TestClient) -> int:
        return self.upload(client).json()["id"]

    @patch("answer_question.call_deepseek", return_value=deepseek_reply("Apples are red [S1, page 1]."))
    def test_question_is_answered_from_stored_vectors(self, call_deepseek) -> None:
        client = self.client()
        document_id = self.ready_document(client)
        self.embedder.calls.clear()

        response = client.post(
            f"/documents/{document_id}/questions", json={"question": "What colour are apples?"}
        )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer"], "Apples are red [S1, page 1].")
        self.assertEqual(body["sources"][0]["source_pages"][0], 1)
        self.assertEqual(body["citation_check"]["invalid"], [])
        self.assertEqual(body["usage"], {"total_tokens": 42})
        # Only the question was embedded; the chunk vectors came from the database.
        self.assertEqual(self.embedder.calls, ["query: What colour are apples?"])
        self.assertEqual(call_deepseek.call_args.kwargs["model"], "test-model")

    def test_invalid_questions_are_rejected(self) -> None:
        client = self.client()
        document_id = self.ready_document(client)
        bodies = [
            {"question": "   "},
            {"question": "x" * 1001},
            {"question": "q", "top_k": 6},
            {"question": "q", "top_k": 3, "candidate_k": 2},
            {},
        ]
        for body in bodies:
            with self.subTest(body=body):
                response = client.post(f"/documents/{document_id}/questions", json=body)
                self.assertEqual(response.status_code, 422)

    def test_unknown_document_is_not_found(self) -> None:
        response = self.client().post("/documents/999/questions", json={"question": "q"})

        self.assertEqual(response.status_code, 404)

    def test_document_still_processing_is_a_conflict(self) -> None:
        document_id = self.add_processing_document()
        client = self.client()
        # Startup failed the document; set it back to processing as if a task were running.
        with closing(db.connect(self.settings.db_path)) as conn, conn:
            conn.execute("UPDATE documents SET status = 'processing' WHERE id = ?", (document_id,))

        response = client.post(f"/documents/{document_id}/questions", json={"question": "q"})

        self.assertEqual(response.status_code, 409)

    def test_document_from_another_embedding_model_is_a_conflict(self) -> None:
        client = self.client()
        document_id = self.ready_document(client)
        with closing(db.connect(self.settings.db_path)) as conn, conn:
            conn.execute(
                "UPDATE documents SET embedding_model = 'old-model' WHERE id = ?", (document_id,)
            )

        response = client.post(f"/documents/{document_id}/questions", json={"question": "q"})

        self.assertEqual(response.status_code, 409)
        self.assertIn("old-model", response.json()["detail"])

    def test_missing_api_key_is_unavailable(self) -> None:
        client = self.client(api_key="")
        document_id = self.ready_document(client)

        response = client.post(f"/documents/{document_id}/questions", json={"question": "apples?"})

        self.assertEqual(response.status_code, 503)

    def test_deepseek_failures_map_to_gateway_errors(self) -> None:
        client = self.client()
        document_id = self.ready_document(client)
        for error, status in [(DeepSeekTimeout("slow"), 504), (DeepSeekError("down"), 502)]:
            with self.subTest(status=status), patch("answer_question.call_deepseek", side_effect=error):
                response = client.post(
                    f"/documents/{document_id}/questions", json={"question": "apples?"}
                )
                self.assertEqual(response.status_code, status)


class DeleteTests(ApiTestCase):
    def test_deleted_document_is_gone(self) -> None:
        client = self.client()
        document_id = self.upload(client).json()["id"]

        self.assertEqual(client.delete(f"/documents/{document_id}").status_code, 204)

        self.assertEqual(client.get(f"/documents/{document_id}").status_code, 404)

    def test_document_still_processing_cannot_be_deleted(self) -> None:
        document_id = self.add_processing_document()
        client = self.client()
        with closing(db.connect(self.settings.db_path)) as conn, conn:
            conn.execute("UPDATE documents SET status = 'processing' WHERE id = ?", (document_id,))

        self.assertEqual(client.delete(f"/documents/{document_id}").status_code, 409)

    def test_unknown_document_is_not_found(self) -> None:
        self.assertEqual(self.client().delete("/documents/999").status_code, 404)


if __name__ == "__main__":
    unittest.main()
