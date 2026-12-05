"""HTTP API: upload a PDF once, then ask questions about it.

Run with: .venv/bin/uvicorn backend.main:app
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException, Response, UploadFile

from backend import db, pipeline
from backend.pipeline import (
    DeepSeekConfig,
    DeepSeekError,
    DeepSeekTimeout,
    Models,
    load_env_file,
    resolve_deepseek_config,
)
from backend.schemas import Answer, Document, DocumentCreated, Health, QuestionRequest


@dataclass
class Settings:
    db_path: str = "data/rag.db"
    max_upload_bytes: int = 20 * 1024 * 1024
    allow_model_download: bool = False
    env_file: Path = Path(".env")

    @classmethod
    def from_env(cls, env_file: Path = Path(".env")) -> Settings:
        """Read RAG_* settings from the environment, after filling it from the .env file."""
        # Variables already set in the environment win over the file.
        load_env_file(env_file)
        return cls(
            db_path=os.environ.get("RAG_DB_PATH", cls.db_path),
            max_upload_bytes=int(os.environ.get("RAG_MAX_UPLOAD_MB", "20")) * 1024 * 1024,
            allow_model_download=os.environ.get("RAG_ALLOW_MODEL_DOWNLOAD") == "1",
            env_file=env_file,
        )


def create_app(
    settings: Settings | None = None,
    models: Models | None = None,
    deepseek: DeepSeekConfig | None = None,
) -> FastAPI:
    """Build the app. Tests pass fake models and DeepSeek settings; the server loads real ones."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        Path(settings.db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(db.connect(settings.db_path)) as conn:
            db.init_db(conn)
            # Background tasks die with the process, so their documents can never finish.
            db.fail_unfinished(conn)
        # Loading takes seconds, so it happens once here rather than on every request.
        app.state.models = models or pipeline.load_models(
            local_files_only=not settings.allow_model_download
        )
        if deepseek is not None:
            app.state.deepseek = deepseek
        else:
            api_key, base_url, model = resolve_deepseek_config(settings.env_file, None, None)
            app.state.deepseek = DeepSeekConfig(api_key, base_url, model)
        yield

    app = FastAPI(title="PDF RAG API", lifespan=lifespan)

    @contextmanager
    def open_db() -> Iterator[sqlite3.Connection]:
        # One connection per request: a SQLite connection may not move between
        # the threads FastAPI runs sync endpoints on.
        with closing(db.connect(settings.db_path)) as conn:
            yield conn

    def existing_document(conn: sqlite3.Connection, document_id: int) -> dict:
        document = db.get_document(conn, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found")
        return document

    @app.get("/health", response_model=Health)
    def health() -> Health:
        models: Models = app.state.models
        return Health(
            status="ok",
            embedding_model=models.embedding_name,
            rerank_model=models.rerank_name,
        )

    @app.post("/documents", status_code=202, response_model=DocumentCreated)
    def upload_document(
        file: UploadFile,
        background_tasks: BackgroundTasks,
        response: Response,
    ) -> DocumentCreated:
        # Read one byte past the limit to detect an oversized file without reading all of it.
        data = file.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="File is too large")
        # The extension and content type come from the client; the file header does not lie.
        if not data.startswith(b"%PDF-"):
            raise HTTPException(status_code=415, detail="File is not a PDF")

        file_name = Path(file.filename or "upload.pdf").name
        sha256 = hashlib.sha256(data).hexdigest()
        with open_db() as conn:
            existing = db.find_document_by_sha256(conn, sha256)
            if existing is None:
                try:
                    document_id = db.create_document(
                        conn, file_name, sha256, datetime.now(timezone.utc).isoformat()
                    )
                except sqlite3.IntegrityError:
                    # The same file arrived in a parallel request first.
                    existing = db.find_document_by_sha256(conn, sha256)
            if existing is not None:
                # Uploading a failed file again retries it; anything else returns the stored document.
                if existing["status"] == "failed" and db.restart_failed(conn, existing["id"]):
                    document_id = existing["id"]
                    file_name = existing["file_name"]
                else:
                    response.status_code = 200
                    current = db.get_document(conn, existing["id"]) or dict(existing)
                    return DocumentCreated(
                        id=current["id"], file_name=current["file_name"], status=current["status"]
                    )

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporary:
            temporary.write(data)
        background_tasks.add_task(
            pipeline.process_document,
            settings.db_path,
            document_id,
            Path(temporary.name),
            app.state.models,
        )
        return DocumentCreated(id=document_id, file_name=file_name, status="processing")

    @app.get("/documents", response_model=list[Document])
    def list_documents() -> list[dict]:
        with open_db() as conn:
            return db.list_documents(conn)

    @app.get("/documents/{document_id}", response_model=Document)
    def get_document(document_id: int) -> dict:
        with open_db() as conn:
            return existing_document(conn, document_id)

    @app.post("/documents/{document_id}/questions", response_model=Answer)
    def ask(document_id: int, request: QuestionRequest) -> dict:
        deepseek_config: DeepSeekConfig = app.state.deepseek
        if not deepseek_config.api_key:
            raise HTTPException(status_code=503, detail="DEEPSEEK_API_KEY is not configured")

        with open_db() as conn:
            document = existing_document(conn, document_id)
            if document["status"] != "ready":
                raise HTTPException(
                    status_code=409, detail=f"Document is {document['status']}, not ready"
                )
            models: Models = app.state.models
            # Vectors from another embedding model live in a different space, so
            # comparing them with this model's question vector would rank nonsense.
            if document["embedding_model"] != models.embedding_name:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Document was embedded with {document['embedding_model']}, "
                        f"but the server uses {models.embedding_name}. Delete and upload it again."
                    ),
                )
            chunks, vectors = db.load_chunks(conn, document_id)

        try:
            result = pipeline.answer(
                chunks,
                vectors,
                request.question,
                request.top_k,
                request.candidate_k,
                models,
                deepseek_config,
            )
        except DeepSeekTimeout:
            raise HTTPException(status_code=504, detail="DeepSeek did not answer in time")
        except DeepSeekError as exc:
            raise HTTPException(status_code=502, detail=f"DeepSeek request failed: {exc}")
        return result

    @app.delete("/documents/{document_id}", status_code=204)
    def delete_document(document_id: int) -> Response:
        with open_db() as conn:
            document = existing_document(conn, document_id)
            # Its background task would otherwise write chunks for a deleted document.
            if document["status"] == "processing":
                raise HTTPException(status_code=409, detail="Document is still processing")
            db.delete_document(conn, document_id)
        return Response(status_code=204)

    return app


app = create_app()
