from __future__ import annotations

import bisect
import hashlib
import re
from pathlib import Path

from src.llm.objdesc import build_embed_text
from src.utils.config import Settings
from src.utils.schemas import Chunk

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def md_files(corpus_dir: Path) -> list[Path]:
    return sorted(p for p in corpus_dir.rglob("*.md") if p.is_file())


def _chunk_id(rel: str, scheme: str, idx: int) -> str:
    return hashlib.md5(f"{rel}|{scheme}|{idx}".encode("utf-8")).hexdigest()[:12]


def _line_map(lines: list[str]) -> list[int]:
    offsets, pos = [], 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln) + 1
    return offsets


def _fixed_chunks(rel: str, lines: list[str], text: str, meta: dict, settings: Settings, scheme: str = "fixed", id_base: int = 0) -> list[Chunk]:
    size = max(settings.fixed_chunk_size, 100)
    overlap = min(settings.fixed_chunk_overlap, size - 1)
    offsets = _line_map(lines)

    def line_of(char_pos: int) -> int:
        return max(1, bisect.bisect_right(offsets, char_pos))

    chunks: list[Chunk] = []
    idx, start = id_base, 0
    while start < len(text):
        end = min(start + size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(
                id=_chunk_id(rel, scheme, idx),
                scheme=scheme,
                rel_path=rel,
                line_start=line_of(start),
                line_end=line_of(min(max(start, end - 1), max(len(text) - 1, 0))),
                text=piece,
                **meta,
            ))
            idx += 1
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def _structural_chunks(rel: str, lines: list[str], meta: dict, settings: Settings) -> list[Chunk]:
    blocks: list[tuple[str, list[str]]] = []
    heading, cur = "", []
    for ln in lines:
        if HEADING_RE.match(ln):
            if cur:
                blocks.append((heading, cur))
            heading, cur = ln.strip(), []
        cur.append(ln)
    if cur:
        blocks.append((heading, cur))

    chunks: list[Chunk] = []
    line_no, idx = 1, 0
    for heading, blines in blocks:
        n = len(blines)
        btext = "\n".join(blines)
        if btext.strip():
            if len(btext) <= settings.max_section_chars or n <= 1:
                chunks.append(Chunk(
                    id=_chunk_id(rel, "structural", idx),
                    scheme="structural",
                    rel_path=rel,
                    line_start=line_no,
                    line_end=line_no + n - 1,
                    heading=heading,
                    text=btext.strip(),
                    **meta,
                ))
                idx += 1
            else:
                subs = _fixed_chunks(rel, blines, btext, meta, settings, scheme="structural", id_base=idx)
                for s in subs:
                    s.heading = heading
                chunks.extend(subs)
                idx += len(subs)
        line_no += n
    return chunks


def chunk_file(path: Path, rel: str, scheme: str, meta: dict, settings: Settings) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if scheme == "structural":
        chunks = _structural_chunks(rel, lines, meta, settings)
    else:
        chunks = _fixed_chunks(rel, lines, text, meta, settings)
    if settings.object_descriptions:
        for c in chunks:
            c.embed_text = build_embed_text(c.text, settings)
    return chunks


def build_all_chunks(settings: Settings) -> list[Chunk]:
    from .ingest import load_manifest

    manifest = load_manifest(settings)
    chunks: list[Chunk] = []
    for path in md_files(settings.corpus_dir):
        rel = path.relative_to(settings.corpus_dir).as_posix()
        meta = manifest.get(rel, {})
        meta = {"title": meta.get("title", ""), "url": meta.get("source_url", "")}
        chunks += chunk_file(path, rel, "fixed", meta, settings)
        chunks += chunk_file(path, rel, "structural", meta, settings)
    return chunks