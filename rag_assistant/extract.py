"""
Extract plain text from PDF or DOCX (same logic as ingestion). Useful for previews and scripts.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from .loaders import extract_docx_text, extract_pdf_text

app = typer.Typer(add_completion=False, help="Extract text from PDF or DOCX files.")
console = Console()


@app.command()
def main(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Path to .pdf or .docx"),
    pages: bool = typer.Option(False, "--pages", help="For PDF: print one page per section with page headers."),
):
    ext = path.suffix.lower()
    if ext not in (".pdf", ".docx"):
        console.print(f"[red]Unsupported extension[/red] {ext}. Expected .pdf or .docx.")
        raise typer.Exit(1)

    if ext == ".pdf":
        full, page_texts = extract_pdf_text(path)
        if not full or len(full.strip()) < 20:
            console.print("[yellow]Warning:[/yellow] little or no text extracted (scanned PDF?).")
        if pages:
            for i, t in enumerate(page_texts, start=1):
                console.print(f"\n--- Page {i} ---\n")
                console.print(t or "(empty)")
        else:
            console.print(full)
        raise typer.Exit(0)

    text = extract_docx_text(path)
    if not text or len(text.strip()) < 20:
        console.print("[yellow]Warning:[/yellow] little or no text extracted.")
    console.print(text)


if __name__ == "__main__":
    app()
