from __future__ import annotations

import json
from pathlib import Path

from src.utils.schemas import Chunk


def chunks_path(index_dir: Path) -> Path:
    return index_dir / "chunks.jsonl"


def save_chunks(path: Path, chunks: list[Chunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.model_dump(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    if not path.exists():
        return []
    return [Chunk.model_validate(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ReverseIndex:
    def __init__(self, chunks: list[Chunk]):
        self.by_path: dict[str, list[Chunk]] = {}
        for c in chunks:
            self.by_path.setdefault(c.rel_path, []).append(c)

    def ids_for_lines(self, rel_path: str, start: int, end: int, scheme: str | None = None) -> list[str]:
        ids = []
        for c in self.by_path.get(rel_path, []):
            if scheme and c.scheme != scheme:
                continue
            if c.line_start <= end and start <= c.line_end:
                ids.append(c.id)
        return list(dict.fromkeys(ids))