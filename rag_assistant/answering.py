from __future__ import annotations

from typing import Iterable

from .chunking import iter_sentences
from .retrieval import RetrievedChunk


def grounded_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    """
    Grounded, citation-friendly answer without an LLM:
    - If nothing retrieved, refuse.
    - Otherwise, extract top sentences with highest keyword overlap to the question.
    """
    if not chunks:
        return "I can’t find this in the indexed documents. Try rephrasing or adding a filter (doc_type/department/year)."

    q_tokens = {t for t in _tokens(question) if t not in _STOPWORDS}
    scored_sents: list[tuple[float, str]] = []
    for c in chunks:
        for s in iter_sentences(c.text):
            s_tokens = {t for t in _tokens(s) if t not in _STOPWORDS}
            if not s_tokens:
                continue
            overlap = len(q_tokens & s_tokens)
            # Require at least 2 overlapping content words to avoid unrelated matches
            if overlap < 2:
                continue
            score = overlap / (len(q_tokens) ** 0.5 + 1e-6)
            scored_sents.append((score, s.strip()))

    scored_sents.sort(key=lambda x: x[0], reverse=True)
    picked: list[str] = []
    seen = set()
    for _, s in scored_sents:
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        picked.append(s)
        if len(picked) >= 4:
            break

    if not picked:
        return "I can’t find a supported answer in the retrieved passages for this question. Try adding a filter (doc_type/department) or re-ingesting the relevant policy document."

    return " ".join(picked)


def _tokens(text: str) -> Iterable[str]:
    cur = []
    for ch in text.lower():
        if ch.isalnum():
            cur.append(ch)
        else:
            if cur:
                yield "".join(cur)
                cur = []
    if cur:
        yield "".join(cur)


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "be",
    "can",
    "do",
    "does",
    "for",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "who",
    "why",
    "with",
    "you",
    "your",
}

