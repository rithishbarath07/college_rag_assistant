from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

from .models import AskRequest, Citation
from .store import _tokenize, ensure_persist_dir, load_bm25, open_chroma_collection


Mode = Literal["semantic", "keyword", "hybrid"]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float


def retrieve(
    *,
    persist_dir: Path,
    request: AskRequest,
    embedding_model: str,
) -> list[RetrievedChunk]:
    if request.mode == "semantic":
        return retrieve_semantic(persist_dir=persist_dir, request=request, embedding_model=embedding_model)
    if request.mode == "keyword":
        return retrieve_keyword(persist_dir=persist_dir, request=request)
    return retrieve_hybrid(persist_dir=persist_dir, request=request, embedding_model=embedding_model)


def _passes_access(meta: dict[str, Any], *, allow_internal: bool) -> bool:
    lvl = meta.get("access_level") or "public"
    if lvl == "internal" and not allow_internal:
        return False
    return True


def _passes_active(meta: dict[str, Any], *, active_only: bool) -> bool:
    if not active_only:
        return True
    return bool(meta.get("active", True))


def _passes_filters(meta: dict[str, Any], filters: dict[str, str]) -> bool:
    for k, v in filters.items():
        if v is None:
            continue
        mv = meta.get(k)
        if mv is None:
            return False
        if str(mv).lower() != str(v).lower():
            return False
    return True


def _filter_chunks(chunks: Iterable[RetrievedChunk], request: AskRequest) -> list[RetrievedChunk]:
    out: list[RetrievedChunk] = []
    for c in chunks:
        if not _passes_access(c.metadata, allow_internal=request.allow_internal):
            continue
        if not _passes_active(c.metadata, active_only=request.active_only):
            continue
        if not _passes_filters(c.metadata, request.filters):
            continue
        out.append(c)
    return out


def retrieve_semantic(*, persist_dir: Path, request: AskRequest, embedding_model: str) -> list[RetrievedChunk]:
    paths = ensure_persist_dir(persist_dir)
    collection = open_chroma_collection(paths, embedding_model=embedding_model)

    n = max(request.top_k * 4, request.top_k)
    res = collection.query(query_texts=[request.question], n_results=n, include=["documents", "metadatas", "distances"])
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    chunks: list[RetrievedChunk] = []
    for cid, txt, meta, dist in zip(ids, docs, metas, dists):
        score = float(1.0 - (dist or 0.0))
        chunks.append(RetrievedChunk(chunk_id=cid, text=txt, metadata=meta, score=score))

    chunks = _filter_chunks(chunks, request)
    chunks.sort(key=lambda x: x.score, reverse=True)
    return chunks[: request.top_k]


def retrieve_keyword(*, persist_dir: Path, request: AskRequest) -> list[RetrievedChunk]:
    paths = ensure_persist_dir(persist_dir)
    payload = load_bm25(paths)
    if not payload:
        return []
    bm25 = payload["bm25_state"]
    chunk_ids: list[str] = payload["chunk_ids"]
    texts: list[str] = payload["texts"]
    metas: list[dict[str, Any]] = payload["metadatas"]

    q = _tokenize(request.question)
    scores = bm25.get_scores(q)
    idxs = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[: max(request.top_k * 6, request.top_k)]

    chunks = [
        RetrievedChunk(chunk_id=chunk_ids[i], text=texts[i], metadata=metas[i], score=float(scores[i]))
        for i in idxs
    ]
    chunks = _filter_chunks(chunks, request)
    chunks.sort(key=lambda x: x.score, reverse=True)
    return chunks[: request.top_k]


def retrieve_hybrid(*, persist_dir: Path, request: AskRequest, embedding_model: str) -> list[RetrievedChunk]:
    base = request.model_dump(exclude={"top_k", "mode"})
    sem = retrieve_semantic(
        persist_dir=persist_dir,
        request=AskRequest(**base, top_k=max(request.top_k * 4, request.top_k), mode="semantic"),
        embedding_model=embedding_model,
    )
    key = retrieve_keyword(
        persist_dir=persist_dir,
        request=AskRequest(**base, top_k=max(request.top_k * 6, request.top_k), mode="keyword"),
    )

    by_id: dict[str, RetrievedChunk] = {}
    for c in sem:
        by_id[c.chunk_id] = c
    for c in key:
        if c.chunk_id in by_id:
            # placeholder score merge later
            pass
        else:
            by_id[c.chunk_id] = c

    sem_scores = {c.chunk_id: c.score for c in sem}
    key_scores = {c.chunk_id: c.score for c in key}

    sem_norm = _minmax(sem_scores)
    key_norm = _minmax(key_scores)

    merged: list[RetrievedChunk] = []
    for cid, base in by_id.items():
        s = 0.65 * sem_norm.get(cid, 0.0) + 0.35 * key_norm.get(cid, 0.0)
        merged.append(RetrievedChunk(chunk_id=cid, text=base.text, metadata=base.metadata, score=float(s)))

    merged = _filter_chunks(merged, request)
    merged.sort(key=lambda x: x.score, reverse=True)
    return merged[: request.top_k]


def _minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo = min(vals)
    hi = max(vals)
    if hi <= lo:
        return {k: 1.0 for k in scores}
    return {k: (float(v) - lo) / (hi - lo) for k, v in scores.items()}


def to_citations(chunks: list[RetrievedChunk], *, max_snippet_chars: int = 260) -> list[Citation]:
    cits: list[Citation] = []
    for c in chunks:
        snippet = c.text.strip().replace("\n", " ")
        if len(snippet) > max_snippet_chars:
            snippet = snippet[: max_snippet_chars - 1].rstrip() + "…"
        cits.append(
            Citation(
                title=str(c.metadata.get("title") or "Unknown"),
                source_path=str(c.metadata.get("source_path") or ""),
                snippet=snippet,
                page=c.metadata.get("page"),
                score=float(c.score),
            )
        )
    return cits

