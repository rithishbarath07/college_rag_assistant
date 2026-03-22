from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from .models import DocumentMeta, LoadedDocument
from .utils import clean_whitespace, guess_title_from_filename, normalize_path, parse_date_maybe, read_text_file


SUPPORTED_EXTS = {".pdf", ".docx", ".html", ".htm", ".txt", ".md"}


def _sidecar_meta_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.yaml")


def load_sidecar_metadata(path: Path) -> dict[str, Any]:
    meta_path = _sidecar_meta_path(path)
    if not meta_path.exists():
        return {}
    raw = yaml.safe_load(meta_path.read_text(encoding="utf-8", errors="ignore"))
    return raw or {}


def _build_meta(path: Path, sidecar: dict[str, Any]) -> DocumentMeta:
    title = str(sidecar.get("title") or guess_title_from_filename(path))
    doc_type = str(sidecar.get("doc_type") or "unknown")
    department = sidecar.get("department")
    semester = sidecar.get("semester")
    version = sidecar.get("version")
    last_updated = parse_date_maybe(sidecar.get("last_updated"))
    access_level = str(sidecar.get("access_level") or "public")
    tags = sidecar.get("tags") or []
    if not isinstance(tags, list):
        tags = [str(tags)]
    tags = [str(t) for t in tags]

    return DocumentMeta(
        title=title,
        doc_type=doc_type,
        department=str(department) if department is not None else None,
        semester=str(semester) if semester is not None else None,
        version=str(version) if version is not None else None,
        last_updated=last_updated,
        access_level=access_level if access_level in ("public", "internal") else "public",
        tags=tags,
        source_path=normalize_path(path),
        source_ext=path.suffix.lower(),
    )


def extract_pdf_pages(path: Path | str) -> list[str]:
    """Extract text per page from a PDF (empty string for unreadable pages)."""
    path = Path(path)
    reader = PdfReader(str(path))
    pages: list[str] = []
    for p in reader.pages:
        try:
            raw = p.extract_text() or ""
        except Exception:
            raw = ""
        pages.append(clean_whitespace(raw))
    return pages


def extract_pdf_text(path: Path | str) -> tuple[str, list[str]]:
    """Return (full_document_text, page_texts) for PDFs. Used by ingestion and CLI."""
    pages = extract_pdf_pages(path)
    full = clean_whitespace("\n\n".join(pages))
    return full, pages


def _docx_table_as_lines(table: Table) -> list[str]:
    lines: list[str] = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells]
        line = " | ".join(c for c in cells if c)
        if line:
            lines.append(line)
    return lines


def extract_docx_text(path: Path | str) -> str:
    """
    Extract text from a DOCX: body order preserved; paragraphs and tables included.
    """
    path = Path(path)
    doc = DocxDocument(str(path))
    parts: list[str] = []
    for child in doc.element.body:
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            if para.text.strip():
                parts.append(para.text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            parts.extend(_docx_table_as_lines(table))
    if not parts:
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text)
        for table in doc.tables:
            parts.extend(_docx_table_as_lines(table))
    return clean_whitespace("\n".join(parts))


def load_pdf(path: Path, meta: DocumentMeta) -> LoadedDocument:
    full, pages = extract_pdf_text(path)
    return LoadedDocument(meta=meta, text=full, pages=pages)


def load_docx(path: Path, meta: DocumentMeta) -> LoadedDocument:
    text = extract_docx_text(path)
    return LoadedDocument(meta=meta, text=text)


def load_html(path: Path, meta: DocumentMeta) -> LoadedDocument:
    html = read_text_file(path)
    soup = BeautifulSoup(html, "lxml")
    text = soup.get_text("\n")
    return LoadedDocument(meta=meta, text=clean_whitespace(text))


def load_text(path: Path, meta: DocumentMeta) -> LoadedDocument:
    return LoadedDocument(meta=meta, text=clean_whitespace(read_text_file(path)))


def load_document(path: Path) -> Optional[LoadedDocument]:
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        return None
    sidecar = load_sidecar_metadata(path)
    meta = _build_meta(path, sidecar)

    if ext == ".pdf":
        return load_pdf(path, meta)
    if ext == ".docx":
        return load_docx(path, meta)
    if ext in (".html", ".htm"):
        return load_html(path, meta)
    if ext in (".txt", ".md"):
        return load_text(path, meta)
    return None

