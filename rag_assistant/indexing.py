from __future__ import annotations

from pathlib import Path
from typing import Any

from .ingestion import build_chunks_for_docs, ingest_from_dir
from .models import IngestStats
from .store import build_and_save_bm25, ensure_persist_dir, open_chroma_collection, save_manifest


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def rebuild_indexes(
    *,
    data_dir: Path,
    persist_dir: Path,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    max_chars: int = 900,
    overlap_chars: int = 160,
) -> IngestStats:
    paths = ensure_persist_dir(persist_dir)

    # Ingest docs
    docs, stats = ingest_from_dir(data_dir)

    # Chunk
    chunk_ids, texts, metadatas = build_chunks_for_docs(docs, max_chars=max_chars, overlap_chars=overlap_chars)
    stats.chunks_indexed = len(chunk_ids)

    # Chroma (semantic)
    collection = open_chroma_collection(paths, embedding_model=embedding_model)
    # Use upsert so rebuilds are safe even if collection isn't cleared.
    collection.upsert(ids=chunk_ids, documents=texts, metadatas=metadatas)

    # BM25 (keyword)
    build_and_save_bm25(paths, chunk_ids=chunk_ids, texts=texts, metadatas=metadatas)

    # Manifest
    manifest: dict[str, Any] = {
        "data_dir": str(data_dir),
        "embedding_model": embedding_model,
        "collection": collection.name,
        "chunks": len(chunk_ids),
        "max_chars": max_chars,
        "overlap_chars": overlap_chars,
    }
    save_manifest(paths, manifest)

    return stats

