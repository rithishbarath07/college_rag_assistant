from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from rank_bm25 import BM25Okapi


DEFAULT_COLLECTION = "chunks"
BM25_PKL = "bm25_store.pkl"
MANIFEST_JSON = "manifest.json"


@dataclass(frozen=True)
class Paths:
    persist_dir: Path

    @property
    def chroma_dir(self) -> Path:
        return self.persist_dir / "chroma"

    @property
    def bm25_path(self) -> Path:
        return self.persist_dir / BM25_PKL

    @property
    def manifest_path(self) -> Path:
        return self.persist_dir / MANIFEST_JSON


def ensure_persist_dir(persist_dir: Path) -> Paths:
    persist_dir.mkdir(parents=True, exist_ok=True)
    return Paths(persist_dir=persist_dir)


def open_chroma_collection(
    paths: Paths,
    *,
    embedding_model: str,
    collection_name: str = DEFAULT_COLLECTION,
):
    paths.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(paths.chroma_dir))
    ef = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    return client.get_or_create_collection(name=collection_name, embedding_function=ef, metadata={"hnsw:space": "cosine"})


def save_manifest(paths: Paths, manifest: dict[str, Any]) -> None:
    paths.manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def load_manifest(paths: Paths) -> dict[str, Any]:
    if not paths.manifest_path.exists():
        return {}
    return json.loads(paths.manifest_path.read_text(encoding="utf-8", errors="ignore"))


def build_and_save_bm25(
    paths: Paths,
    *,
    chunk_ids: list[str],
    texts: list[str],
    metadatas: list[dict[str, Any]],
) -> None:
    corpus_tokens = [_tokenize(t) for t in texts]
    bm25 = BM25Okapi(corpus_tokens)
    payload = {
        "chunk_ids": chunk_ids,
        "texts": texts,
        "metadatas": metadatas,
        "corpus_tokens": corpus_tokens,
        "bm25_state": bm25,
    }
    with open(paths.bm25_path, "wb") as f:
        pickle.dump(payload, f)


def load_bm25(paths: Paths) -> Optional[dict[str, Any]]:
    if not paths.bm25_path.exists():
        return None
    with open(paths.bm25_path, "rb") as f:
        return pickle.load(f)


def _tokenize(text: str) -> list[str]:
    # Lowercase + simple alnum split works well for college policy docs
    out: list[str] = []
    cur = []
    for ch in text.lower():
        if ch.isalnum():
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur))
                cur = []
    if cur:
        out.append("".join(cur))
    return out

