from __future__ import annotations

import shutil
from pathlib import Path

import typer
from rich.console import Console

from .indexing import DEFAULT_EMBEDDING_MODEL, rebuild_indexes


app = typer.Typer(add_completion=False, help="Ingest and index documents into Chroma + BM25.")
console = Console()


@app.command()
def main(
    data_dir: Path = typer.Option(..., exists=True, file_okay=False, dir_okay=True, help="Folder containing documents."),
    persist_dir: Path = typer.Option(..., help="Folder to store indexes."),
    embedding_model: str = typer.Option(DEFAULT_EMBEDDING_MODEL, help="SentenceTransformers model name."),
    rebuild: bool = typer.Option(False, help="Delete existing index store before ingesting."),
    max_chars: int = typer.Option(900, help="Max chars per chunk."),
    overlap_chars: int = typer.Option(160, help="Overlap chars between chunks."),
):
    if rebuild and persist_dir.exists():
        shutil.rmtree(persist_dir, ignore_errors=True)

    console.print(f"[bold]Indexing[/bold] from {data_dir} -> {persist_dir}")
    stats = rebuild_indexes(
        data_dir=data_dir,
        persist_dir=persist_dir,
        embedding_model=embedding_model,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    console.print(
        f"[green]Done[/green]. docs_seen={stats.documents_seen} docs_indexed={stats.documents_indexed} "
        f"chunks={stats.chunks_indexed} skipped_empty={stats.skipped_empty}"
    )


if __name__ == "__main__":
    app()

