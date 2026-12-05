"""Request and response bodies of the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


Status = Literal["processing", "ready", "failed"]


class DocumentCreated(BaseModel):
    id: int
    file_name: str
    status: Status


class Document(BaseModel):
    id: int
    file_name: str
    status: Status
    error: str | None
    page_count: int | None
    ocr_pages: int | None
    chunk_count: int
    created_at: str


class QuestionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=2, ge=1, le=5)
    candidate_k: int = Field(default=20, ge=1, le=50)

    @model_validator(mode="after")
    def top_k_within_candidates(self) -> QuestionRequest:
        # Reranking can only return chunks that recall found.
        if self.top_k > self.candidate_k:
            raise ValueError("top_k cannot be larger than candidate_k")
        return self


class Source(BaseModel):
    source_id: str
    page_range: str | None
    source_pages: list[int]
    rerank_score: float
    text: str


class Answer(BaseModel):
    answer: str
    sources: list[Source]
    citation_check: dict[str, Any]
    usage: dict[str, Any]


class Health(BaseModel):
    status: Literal["ok"]
    embedding_model: str
    rerank_model: str
