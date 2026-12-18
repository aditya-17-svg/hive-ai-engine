"""Pydantic data models shared across scanners, storage, and the research agent."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

SourceType = Literal["wikipedia", "youtube", "web"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_content_hash(text: str) -> str:
    """Return deterministic SHA-256 hex digest for document content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ScannedDocument(BaseModel):
    """Cleaned document extracted from Wikipedia, YouTube, or a public web page."""

    url: str
    title: str
    source: SourceType
    content: str
    query: str = ""
    published_at: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    fetched_at: str = Field(default_factory=_utc_now_iso)
    content_hash: str = ""

    @model_validator(mode="after")
    def _populate_hash(self) -> ScannedDocument:
        if not self.content_hash:
            self.content_hash = compute_content_hash(self.content)
        return self


class TextChunk(BaseModel):
    """Chunked passage belonging to a ScannedDocument."""

    chunk_id: str
    doc_url: str
    doc_title: str
    source: SourceType
    chunk_index: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Search result combining lexical BM25 and dense vector scores."""

    chunk: TextChunk
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0


class ScanError(BaseModel):
    """Non-fatal error encountered while scanning a single target or source."""

    source: SourceType
    target: str
    reason: str


class ScanSummary(BaseModel):
    """Summary returned after scanning sources and storing into the Knowledge Base."""

    query: str
    scanned_count: int
    stored_count: int
    skipped_count: int
    chunks_created: int
    documents: list[ScannedDocument] = Field(default_factory=list)
    errors: list[ScanError] = Field(default_factory=list)


class AnswerResult(BaseModel):
    """Grounded answer produced by the ResearchAgent."""

    question: str
    answer: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    model_used: str
    tier_used: str
    backend_used: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
