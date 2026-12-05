from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import typer

from src.utils.config import Settings, get_settings

app = typer.Typer(help="Базовый и агентский RAG по документации PostgreSQL 17")


def _settings(corpus_dir: str = "", index_dir: str = "", questions_file: str = "") -> Settings:
    settings = get_settings()
    updates = {}
    if corpus_dir:
        updates["corpus_dir"] = Path(corpus_dir)
    if index_dir:
        updates["index_dir"] = Path(index_dir)
    if questions_file:
        updates["questions_file"] = Path(questions_file)
    return settings.model_copy(update=updates) if updates else settings


def _prefix(value: str) -> str:
    if value and not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("prefix может содержать только буквы, цифры, _ и -")
    return value


@app.command()
def download(overwrite: bool = False) -> None:
    from src.utils.download import download_corpus

    result = download_corpus(get_settings(), overwrite=overwrite)
    print(json.dumps(result, ensure_ascii=False, indent=2))


@app.command()
def ingest(raw_dir: str = "", corpus_dir: str = "") -> None:
    from src.utils.ingest import ingest as do_ingest

    settings = _settings(corpus_dir=corpus_dir)
    result = do_ingest(settings, Path(raw_dir) if raw_dir else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


@app.command()
def index(corpus_dir: str = "", index_dir: str = "", scheme: str = "both") -> None:
    from src.utils.chunking import build_all_chunks
    from src.db.chunk_store import chunks_path, save_chunks
    from src.llm.embeddings import embed_texts
    from src.db.fts_index import build as build_fts
    from src.db.vector_index import ensure_collection, get_client, upsert_chunks

    if scheme not in ("both", "fixed", "structural"):
        raise ValueError("scheme должен быть both, fixed или structural")
    settings = _settings(corpus_dir=corpus_dir, index_dir=index_dir)
    all_chunks = build_all_chunks(settings)
    schemes = ["fixed", "structural"] if scheme == "both" else [scheme]
    selected = [chunk for chunk in all_chunks if chunk.scheme in schemes]
    if not selected:
        raise ValueError("Корпус не содержит фрагментов для индексации")
    save_chunks(chunks_path(settings.index_dir), selected)
    client = get_client(settings)
    try:
        for current_scheme in schemes:
            subset = [chunk for chunk in selected if chunk.scheme == current_scheme]
            vectors = embed_texts(settings, [chunk.embed_text or chunk.text for chunk in subset])
            ensure_collection(client, current_scheme, len(vectors[0]))
            upsert_chunks(client, current_scheme, subset, vectors)
            print(f"индекс '{current_scheme}': {len(subset)} фрагментов, dim={len(vectors[0])}")
    finally:
        client.close()
    build_fts(settings.index_dir / "fts.sqlite", selected)
    print(f"chunks.jsonl и FTS5: {len(selected)} фрагментов")


@app.command("compare-chunking")
def compare_chunking(
    k: int = 0,
    rationale: str = "",
    questions_file: str = "",
    corpus_dir: str = "",
    index_dir: str = "",
) -> None:
    from src.utils.evaluate import run_chunking_comparison

    settings = _settings(corpus_dir=corpus_dir, index_dir=index_dir, questions_file=questions_file)
    result = run_chunking_comparison(settings, k=k or None, rationale=rationale)
    print(json.dumps(result, ensure_ascii=False, indent=2))


@app.command()
def ask(question: str, corpus_dir: str = "", index_dir: str = "") -> None:
    from src.llm.baseline_rag import run_baseline

    settings = _settings(corpus_dir=corpus_dir, index_dir=index_dir)
    record = run_baseline(settings, question)
    print(json.dumps(record.model_dump(), ensure_ascii=False, indent=2))


@app.command()
def agent(question: str, corpus_dir: str = "", index_dir: str = "") -> None:
    from src.llm.agent import run_agent

    settings = _settings(corpus_dir=corpus_dir, index_dir=index_dir)
    journal = settings.results_dir / f"agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    record = run_agent(settings, question, journal_path=journal)
    print(json.dumps(record.model_dump(), ensure_ascii=False, indent=2))
    print(f"журнал: {journal}")


@app.command()
def evaluate(
    limit: int = 0,
    modes: str = "both",
    questions_file: str = "",
    prefix: str = "",
    corpus_dir: str = "",
    index_dir: str = "",
) -> None:
    from src.utils.evaluate import run_evaluation

    settings = _settings(corpus_dir=corpus_dir, index_dir=index_dir, questions_file=questions_file)
    result = run_evaluation(settings, limit=limit, modes=modes, prefix=_prefix(prefix))
    print(json.dumps(result, ensure_ascii=False, indent=2))


@app.command()
def report(questions_file: str = "", prefix: str = "") -> None:
    from src.utils.evaluate import build_report_from_saved

    settings = _settings(questions_file=questions_file)
    path = build_report_from_saved(settings, prefix=_prefix(prefix))
    print(path)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    app()
