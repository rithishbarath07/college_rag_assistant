from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .answering import grounded_answer
from .indexing import DEFAULT_EMBEDDING_MODEL
from .models import AskRequest, AskResponse
from .retrieval import retrieve, to_citations


app = typer.Typer(add_completion=False, help="Ask questions against the indexed document store.")
console = Console()


@app.command()
def main(
    persist_dir: Path = typer.Option(..., help="Folder where indexes are stored."),
    question: str = typer.Option(..., help="User question."),
    mode: str = typer.Option("hybrid", help="semantic | keyword | hybrid"),
    top_k: int = typer.Option(6, help="Number of chunks to retrieve."),
    allow_internal: bool = typer.Option(False, help="Allow internal/restricted documents."),
    active_only: bool = typer.Option(True, help="Prefer only latest active versions."),
    department: Optional[str] = typer.Option(None, help="Filter: department"),
    doc_type: Optional[str] = typer.Option(None, help="Filter: doc_type"),
    semester: Optional[str] = typer.Option(None, help="Filter: semester"),
    json_out: bool = typer.Option(False, help="Output full result as JSON."),
    embedding_model: str = typer.Option(DEFAULT_EMBEDDING_MODEL, help="Embedding model (must match ingest)."),
):
    filters = {}
    if department:
        filters["department"] = department
    if doc_type:
        filters["doc_type"] = doc_type
    if semester:
        filters["semester"] = semester

    req = AskRequest(
        question=question,
        top_k=top_k,
        mode=mode,  # type: ignore[arg-type]
        filters=filters,
        allow_internal=allow_internal,
        active_only=active_only,
    )

    chunks = retrieve(persist_dir=persist_dir, request=req, embedding_model=embedding_model)
    answer = grounded_answer(question, chunks)
    citations = to_citations(chunks)
    resp = AskResponse(answer=answer, citations=citations, retrieved_chunks=len(chunks))

    if json_out:
        # model_dump_json encodes datetime (e.g. generated_at) as ISO strings; json.dumps(model_dump()) does not.
        console.print(resp.model_dump_json(indent=2, ensure_ascii=False))
        raise typer.Exit(0)

    console.print("\n[bold]Answer[/bold]\n" + resp.answer + "\n")

    table = Table(title="Citations (top retrieved chunks)", show_lines=True)
    table.add_column("#", style="bold")
    table.add_column("Document")
    table.add_column("Page")
    table.add_column("Score")
    table.add_column("Snippet")
    table.add_column("Source")

    for i, c in enumerate(resp.citations, start=1):
        table.add_row(
            str(i),
            c.title,
            str(c.page or "-"),
            f"{c.score:.3f}",
            c.snippet,
            c.source_path,
        )

    console.print(table)


if __name__ == "__main__":
    app()

