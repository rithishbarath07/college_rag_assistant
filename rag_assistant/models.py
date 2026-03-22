from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


AccessLevel = Literal["public", "internal"]


class DocumentMeta(BaseModel):
    title: str
    doc_type: str = "unknown"
    department: Optional[str] = None
    semester: Optional[str] = None
    version: Optional[str] = None
    last_updated: Optional[date] = None
    access_level: AccessLevel = "public"
    tags: list[str] = Field(default_factory=list)

    source_path: str
    source_ext: str


class LoadedDocument(BaseModel):
    meta: DocumentMeta
    text: str
    pages: Optional[list[str]] = None  # when available (e.g., PDF)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any]


class IngestStats(BaseModel):
    documents_seen: int = 0
    documents_indexed: int = 0
    chunks_indexed: int = 0
    skipped_empty: int = 0
    skipped_restricted: int = 0


class AskRequest(BaseModel):
    question: str
    top_k: int = 6
    mode: Literal["semantic", "keyword", "hybrid"] = "hybrid"
    filters: dict[str, str] = Field(default_factory=dict)
    allow_internal: bool = False
    active_only: bool = True


class Citation(BaseModel):
    title: str
    source_path: str
    snippet: str
    page: Optional[int] = None
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_chunks: int
    generated_at: datetime = Field(default_factory=datetime.utcnow)

