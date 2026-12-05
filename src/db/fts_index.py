from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from src.utils.config import Settings
from src.utils.schemas import Chunk, RetrievedChunk

WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9_]{2,}")


def db_path(settings: Settings) -> Path:
    return settings.index_dir / "fts.sqlite"


def build(db: Path, chunks: list[Chunk]) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE chunks(id TEXT, scheme TEXT, rel_path TEXT, line_start INTEGER, line_end INTEGER, heading TEXT, text TEXT, url TEXT, title TEXT, source_type TEXT);
        CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks', content_rowid='rowid');
        """
    )
    con.executemany(
        "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(c.id, c.scheme, c.rel_path, c.line_start, c.line_end, c.heading, c.text, c.url, c.title, c.source_type) for c in chunks],
    )
    con.execute("INSERT INTO chunks_fts(rowid, text) SELECT rowid, text FROM chunks")
    con.commit()
    con.close()


def _match_query(query: str) -> str:
    words = WORD_RE.findall(query)
    if not words:
        return ""
    return " OR ".join('"' + w.replace('"', "") + '"' for w in words)


def search(settings: Settings, query: str, k: int, scheme: str) -> list[RetrievedChunk]:
    match = _match_query(query)
    if not match:
        return []
    con = sqlite3.connect(db_path(settings))
    try:
        rows = con.execute(
            """
            SELECT c.id, c.rel_path, c.line_start, c.line_end, c.heading, c.text, c.url, c.title, -bm25(chunks_fts) AS score
            FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid
            WHERE chunks_fts MATCH ? AND c.scheme = ?
            ORDER BY score DESC LIMIT ?
            """,
            (match, scheme, k),
        ).fetchall()
    finally:
        con.close()
    return [
        RetrievedChunk(id=r[0], scheme=scheme, rel_path=r[1], line_start=r[2], line_end=r[3],
                        heading=r[4], text=r[5], url=r[6], title=r[7], score=r[8])
        for r in rows
    ]