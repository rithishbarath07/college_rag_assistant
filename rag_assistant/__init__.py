from .loaders import (
    SUPPORTED_EXTS,
    extract_docx_text,
    extract_pdf_pages,
    extract_pdf_text,
    load_document,
)

__all__ = [
    "__version__",
    "SUPPORTED_EXTS",
    "extract_docx_text",
    "extract_pdf_pages",
    "extract_pdf_text",
    "load_document",
]

__version__ = "0.1.0"

