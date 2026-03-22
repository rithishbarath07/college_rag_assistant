# College Student Knowledge Assistant (RAG)

Python RAG system for college documents (PDF/DOCX/HTML/TXT) with:

- Keyword search (BM25)
- Semantic search (embeddings + ChromaDB)
- Hybrid search (BM25 + vector similarity)
- Metadata filtering (dept, doc_type, semester, last_updated, access_level)
- Basic version preference (latest wins)
- Answers grounded **only** in retrieved context + **citations/snippets**

## Quickstart (Windows PowerShell)

Install:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Ingest sample docs (included in `data/`):

```bash
python -m rag_assistant.ingest --data-dir .\data --persist-dir .\rag_store
```

Ask a question:

```bash
python -m rag_assistant.ask --persist-dir .\rag_store --question "What is the minimum attendance required to sit for the semester exam?"
```

## Add your own documents

1. Put files into `data/` (any nested folders are fine).
2. Optional: add a sidecar metadata file next to the document:
   - `MyDoc.pdf.meta.yaml`

Example `*.meta.yaml`:

```yaml
title: Student Handbook
doc_type: handbook
department: cse
semester: null
version: "2025"
last_updated: "2025-07-01"
access_level: public   # public | internal
tags: ["rules", "attendance"]
```

Then re-ingest:

```bash
python -m rag_assistant.ingest --data-dir .\data --persist-dir .\rag_store --rebuild
```

## Notes

- Default embedding model: `sentence-transformers/all-MiniLM-L6-v2` (fast + good baseline).
- Everything is local and designed to be easy to swap to Pinecone/Qdrant/Weaviate later.
- Answers are constrained to retrieved context to reduce hallucinations.

