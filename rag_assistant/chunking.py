from __future__ import annotations

import re
from typing import Iterable


def _split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    *,
    max_chars: int = 900,
    overlap_chars: int = 160,
) -> list[str]:
    """
    Simple, robust chunker for mixed college documents.
    - Split by paragraphs first.
    - Merge until max_chars, then slide with overlap.
    """
    paras = _split_paragraphs(text)
    if not paras:
        return []

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    def flush():
        nonlocal buf, buf_len
        if not buf:
            return
        chunk = "\n\n".join(buf).strip()
        if chunk:
            chunks.append(chunk)
        buf = []
        buf_len = 0

    for p in paras:
        if len(p) > max_chars:
            # hard-wrap long paragraph into windows
            flush()
            start = 0
            while start < len(p):
                end = min(len(p), start + max_chars)
                chunks.append(p[start:end].strip())
                start = max(0, end - overlap_chars)
            continue

        if buf_len + len(p) + 2 <= max_chars:
            buf.append(p)
            buf_len += len(p) + 2
        else:
            flush()
            buf.append(p)
            buf_len = len(p)

    flush()

    # Add overlap between adjacent chunks (char-based)
    if overlap_chars <= 0 or len(chunks) <= 1:
        return chunks

    overlapped: list[str] = []
    prev_tail = ""
    for c in chunks:
        c2 = (prev_tail + "\n\n" + c).strip() if prev_tail else c
        overlapped.append(c2)
        prev_tail = c[-overlap_chars:].strip()
    return overlapped


def iter_sentences(text: str) -> Iterable[str]:
    # very lightweight sentence splitter
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        s = s.strip()
        if s:
            yield s

