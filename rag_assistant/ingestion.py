from __future__ import annotations

import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Optional

from .chunking import chunk_text
from .loaders import SUPPORTED_EXTS, load_document
from .models import IngestStats, LoadedDocument
from .utils import stable_id


def iter_document_paths(data_dir: Path) -> Iterable[Path]:
    for p in data_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS and not p.name.endswith(".meta.yaml"):
            yield p


def _doc_group_key(doc: LoadedDocument) -> tuple[str, str, Optional[str]]:
    return (doc.meta.title.strip().lower(), doc.meta.doc_type.strip().lower(), (doc.meta.department or "").strip().lower() or None)


def _version_rank(doc: LoadedDocument) -> tuple[int, int]:
    """
    Prefer last_updated if present; else try numeric version; else 0.
    Returns (date_rank, version_rank).
    """
    d = doc.meta.last_updated
    date_rank = int(d.toordinal()) if isinstance(d, date) else 0
    v = doc.meta.version or ""
    version_rank = 0
    try:
        version_rank = int("".join(ch for ch in v if ch.isdigit()) or "0")
    except Exception:
        version_rank = 0
    return (date_rank, version_rank)


def mark_active_versions(docs: list[LoadedDocument]) -> dict[str, bool]:
    groups: dict[tuple[str, str, Optional[str]], list[LoadedDocument]] = defaultdict(list)
    for d in docs:
        groups[_doc_group_key(d)].append(d)

    active_by_doc_id: dict[str, bool] = {}
    for _, items in groups.items():
        best = max(items, key=_version_rank)
        for d in items:
            doc_id = stable_id(d.meta.source_path, prefix="doc")
            active_by_doc_id[doc_id] = d is best
    return active_by_doc_id


def build_chunks_for_docs(
    docs: list[LoadedDocument],
    *,
    max_chars: int = 900,
    overlap_chars: int = 160,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """
    Returns (chunk_ids, texts, metadatas)
    """
    active_map = mark_active_versions(docs)

    chunk_ids: list[str] = []
    texts: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for d in docs:
        doc_id = stable_id(d.meta.source_path, prefix="doc")
        is_active = bool(active_map.get(doc_id, True))

        if d.meta.access_level == "internal":
            # still index but tagged; access control is enforced at query time
            pass

        if d.meta.source_ext == ".pdf" and d.pages:
            for i, page_text in enumerate(d.pages):
                for j, c in enumerate(chunk_text(page_text, max_chars=max_chars, overlap_chars=overlap_chars)):
                    cid = stable_id(f"{doc_id}:{i}:{j}:{c[:80]}", prefix="chunk")
                    chunk_ids.append(cid)
                    texts.append(c)
                    metadatas.append(_chunk_meta(d, doc_id, is_active, page=i + 1, chunk_index=j))
        else:
            chunks = chunk_text(d.text, max_chars=max_chars, overlap_chars=overlap_chars)
            for j, c in enumerate(chunks):
                cid = stable_id(f"{doc_id}:{j}:{c[:80]}", prefix="chunk")
                chunk_ids.append(cid)
                texts.append(c)
                metadatas.append(_chunk_meta(d, doc_id, is_active, page=None, chunk_index=j))

    return chunk_ids, texts, metadatas


def _chunk_meta(doc: LoadedDocument, doc_id: str, is_active: bool, *, page: Optional[int], chunk_index: int) -> dict[str, Any]:
    m = doc.meta
    out: dict[str, Any] = {
        "doc_id": doc_id,
        "title": m.title,
        "doc_type": m.doc_type,
        "department": m.department,
        "semester": m.semester,
        "version": m.version,
        "last_updated": m.last_updated.isoformat() if m.last_updated else None,
        "access_level": m.access_level,
        "source_path": m.source_path,
        "source_ext": m.source_ext,
        "page": page,
        "chunk_index": chunk_index,
        "active": is_active,
    }
    # Chroma rejects empty list values for list-typed metadata.
    if m.tags:
        out["tags"] = m.tags
    return out


def ingest_from_dir(data_dir: Path) -> tuple[list[LoadedDocument], IngestStats]:
    stats = IngestStats()
    docs: list[LoadedDocument] = []

    for path in iter_document_paths(data_dir):
        stats.documents_seen += 1
        doc = load_document(path)
        if not doc:
            continue
        if not doc.text or len(doc.text.strip()) < 20:
            stats.skipped_empty += 1
            continue
        docs.append(doc)
        stats.documents_indexed += 1

    return docs, stats

