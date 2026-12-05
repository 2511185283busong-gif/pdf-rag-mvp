"""Connect the API to the parsing, chunking, retrieval and answering code in scripts/."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend import db

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from answer_question import (  # noqa: E402
    DeepSeekError,
    DeepSeekTimeout,
    answer_from_context,
    load_env_file,
    resolve_deepseek_config,
)
from chunk_json import (  # noqa: E402
    DEFAULT_MAX_CHARS,
    DEFAULT_OVERLAP_CHARS,
    DEFAULT_TARGET_CHARS,
    build_chunks_from_parsed,
)
from context_builder import build_context_from_chunks  # noqa: E402
from parse_pdf import parse_pdf  # noqa: E402
from rerank_search import (  # noqa: E402
    DEFAULT_RERANK_MODEL,
    encode_passages,
    load_embedding_model,
    load_rerank_model,
)
from semantic_search import DEFAULT_MODEL  # noqa: E402


MIN_TEXT_CHARS = 20
MAX_CONTEXT_CHARS = 3000
MAX_CHUNK_CHARS = 1200
MAX_ANSWER_TOKENS = 600
TEMPERATURE = 0.2
DEEPSEEK_TIMEOUT_SECONDS = 60


@dataclass
class Models:
    """Models loaded once at startup and shared by every request."""

    embedder: Any
    reranker: Any
    embedding_name: str = DEFAULT_MODEL
    rerank_name: str = DEFAULT_RERANK_MODEL


@dataclass
class DeepSeekConfig:
    api_key: str
    base_url: str
    model: str


def load_models(local_files_only: bool = True) -> Models:
    return Models(
        embedder=load_embedding_model(DEFAULT_MODEL, local_files_only),
        reranker=load_rerank_model(DEFAULT_RERANK_MODEL, local_files_only),
    )


def process_document(db_path: str, document_id: int, pdf_path: Path, models: Models) -> None:
    """Parse, chunk and embed an uploaded PDF, then store the result.

    Runs as a background task after the upload response, so it records failures in
    the database instead of raising them.
    """
    conn = db.connect(db_path)
    try:
        parsed = parse_pdf(pdf_path, MIN_TEXT_CHARS)
        chunked = build_chunks_from_parsed(
            parsed, DEFAULT_TARGET_CHARS, DEFAULT_MAX_CHARS, DEFAULT_OVERLAP_CHARS
        )
        chunks = chunked["chunks"]
        if not chunks:
            db.mark_failed(conn, document_id, "No text found. The PDF may be scanned and need OCR.")
            return

        vectors = encode_passages(models.embedder, chunks)
        ocr_pages = sum(1 for page in parsed["pages"] if page["needs_ocr"])
        db.save_chunks(
            conn,
            document_id,
            chunks,
            vectors,
            page_count=parsed["document"]["page_count"],
            ocr_pages=ocr_pages,
            embedding_model=models.embedding_name,
        )
    except Exception as exc:  # A background task has no caller to raise to.
        db.mark_failed(conn, document_id, f"{type(exc).__name__}: {exc}")
    finally:
        conn.close()
        pdf_path.unlink(missing_ok=True)


def answer(
    chunks: list[dict[str, Any]],
    vectors: Any,
    question: str,
    top_k: int,
    candidate_k: int,
    models: Models,
    deepseek: DeepSeekConfig,
) -> dict[str, Any]:
    """Answer from stored chunks and vectors, so only the question is embedded."""
    context = build_context_from_chunks(
        chunks=chunks,
        query=question,
        top_k=top_k,
        candidate_k=candidate_k,
        embedding_model=models.embedding_name,
        rerank_model=models.rerank_name,
        max_context_chars=MAX_CONTEXT_CHARS,
        max_chunk_chars=MAX_CHUNK_CHARS,
        embedder=models.embedder,
        reranker=models.reranker,
        passage_vectors=vectors,
    )
    return answer_from_context(
        query=question,
        context_result=context,
        api_key=deepseek.api_key,
        base_url=deepseek.base_url,
        llm_model=deepseek.model,
        max_tokens=MAX_ANSWER_TOKENS,
        temperature=TEMPERATURE,
        thinking="disabled",
        reasoning_effort="high",
        timeout_seconds=DEEPSEEK_TIMEOUT_SECONDS,
    )
