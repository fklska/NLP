from __future__ import annotations

import json
from pathlib import Path

from src.utils.schemas import Chunk


def chunks_path(index_dir: Path) -> Path:
    return index_dir / "chunks.jsonl"


def save_chunks(path: Path, chunks: list[Chunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    if not path.exists():
        return []
    return [
        Chunk.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class ReverseIndex:
    def __init__(self, chunks: list[Chunk]):
        self.by_path: dict[str, list[Chunk]] = {}
        self.by_id: dict[str, Chunk] = {}
        for chunk in chunks:
            self.by_path.setdefault(chunk.rel_path, []).append(chunk)
            self.by_id[chunk.id] = chunk

    def chunks_for_lines(self, rel_path: str, start: int, end: int, scheme: str | None = None) -> list[Chunk]:
        result = []
        for chunk in self.by_path.get(rel_path, []):
            if scheme and chunk.scheme != scheme:
                continue
            if chunk.line_start <= end and start <= chunk.line_end:
                result.append(chunk)
        return result

    def ids_for_lines(self, rel_path: str, start: int, end: int, scheme: str | None = None) -> list[str]:
        return [chunk.id for chunk in self.chunks_for_lines(rel_path, start, end, scheme)]
