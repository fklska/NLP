from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import typer

from src.utils.config import BASE_DIR, Settings, get_settings
from src.utils.schemas import RetrievedChunk

app = typer.Typer(help="Каркас лабораторной № 2: базовый и агентский RAG по документации PostgreSQL")


def _settings(corpus_dir: str = "", index_dir: str = "") -> Settings:
    s = get_settings()
    updates = {}
    if corpus_dir:
        updates["corpus_dir"] = Path(corpus_dir)
    if index_dir:
        updates["index_dir"] = Path(index_dir)
    return s.model_copy(update=updates) if updates else s


def _print_chunk_table(title: str, chunks: list[RetrievedChunk]) -> None:
    print(f"\n=== {title} ===")
    for i, c in enumerate(chunks, 1):
        print(f"{i}. [{c.id}] {c.rel_path} L{c.line_start}-{c.line_end} score={c.score:.4f} | {c.text[:80].replace(chr(10), ' ')}")


@app.command()
def ingest(raw_dir: str = "", corpus_dir: str = "") -> None:
    from src.utils.ingest import ingest as do_ingest

    settings = _settings(corpus_dir)
    result = do_ingest(settings, Path(raw_dir) if raw_dir else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


@app.command()
def index(corpus_dir: str = "", index_dir: str = "", scheme: str = "both") -> None:
    from src.utils.chunking import build_all_chunks
    from src.db.chunk_store import chunks_path, save_chunks
    from src.llm.embeddings import embed_texts
    from src.db.fts_index import build as build_fts
    from src.db.vector_index import ensure_collection, get_client, upsert_chunks

    settings = _settings(corpus_dir, index_dir)
    all_chunks = build_all_chunks(settings)
    schemes = ["fixed", "structural"] if scheme == "both" else [scheme]
    chunks_path(settings.index_dir).parent.mkdir(parents=True, exist_ok=True)
    save_chunks(chunks_path(settings.index_dir), all_chunks)
    client = get_client(settings)
    for s in schemes:
        subset = [c for c in all_chunks if c.scheme == s]
        vectors = embed_texts(settings, [c.embed_text or c.text for c in subset])
        ensure_collection(client, settings, s)
        upsert_chunks(client, s, subset, vectors)
        build_fts(settings.index_dir / "fts.sqlite", subset)
        print(f"индекс '{s}': {len(subset)} фрагментов")
    print(f"chunks.jsonl: {len(all_chunks)} фрагментов (amb schemes)")


@app.command("compare-chunking")
def compare_chunking(k: int = 6, questions_file: str = "", corpus_dir: str = "", index_dir: str = "") -> None:
    from src.utils.evaluate import load_questions
    from src.db.retrieval import vector_search

    settings = _settings(corpus_dir, index_dir)
    qs = load_questions(settings.model_copy(update={"questions_file": Path(questions_file)}) if questions_file else settings)[:3]
    for q in qs:
        for scheme in ("fixed", "structural"):
            _print_chunk_table(f"{q['id']} / {scheme}: {q['question'][:60]}", vector_search(settings, q["question"], k=k, scheme=scheme))


@app.command()
def ask(question: str, corpus_dir: str = "", index_dir: str = "") -> None:
    from src.llm.baseline_rag import run_baseline

    settings = _settings(corpus_dir, index_dir)
    record = run_baseline(settings, question)
    print(json.dumps(record.model_dump(), ensure_ascii=False, indent=2))


@app.command()
def agent(question: str, corpus_dir: str = "", index_dir: str = "") -> None:
    from src.llm.agent import run_agent

    settings = _settings(corpus_dir, index_dir)
    journal = settings.results_dir / f"agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    record = run_agent(settings, question, journal_path=journal)
    print(json.dumps(record.model_dump(), ensure_ascii=False, indent=2))
    print(f"журнал: {journal}")


@app.command()
def evaluate(limit: int = 0, modes: str = "both", corpus_dir: str = "", index_dir: str = "") -> None:
    from src.utils.evaluate import run_evaluation

    settings = _settings(corpus_dir, index_dir)
    result = run_evaluation(settings, limit=limit, modes=modes)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    app()