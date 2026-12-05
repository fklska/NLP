from __future__ import annotations

import bisect
import hashlib
import re
from pathlib import Path

from src.llm.objdesc import build_embed_text
from src.utils.config import Settings
from src.utils.schemas import Chunk

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
ANCHOR_RE = re.compile(r"\s+\{#([^}]+)\}\s*$")


def md_files(corpus_dir: Path) -> list[Path]:
    return sorted(path for path in corpus_dir.rglob("*.md") if path.is_file())


def _chunk_id(rel: str, scheme: str, start: int, end: int, text: str) -> str:
    value = f"{rel}|{scheme}|{start}|{end}|{text}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _line_map(lines: list[str]) -> list[int]:
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    return offsets


def _fixed_chunks(
    rel: str,
    lines: list[str],
    text: str,
    meta: dict,
    settings: Settings,
    scheme: str = "fixed",
    line_offset: int = 0,
) -> list[Chunk]:
    size = max(settings.fixed_chunk_size, 100)
    overlap = min(settings.fixed_chunk_overlap, size - 1)
    offsets = _line_map(lines)

    def line_of(char_pos: int) -> int:
        return max(1, bisect.bisect_right(offsets, char_pos))

    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        piece = text[start:end].strip()
        if piece:
            line_start = line_of(start) + line_offset
            line_end = line_of(min(max(start, end - 1), max(len(text) - 1, 0))) + line_offset
            chunks.append(Chunk(
                id=_chunk_id(rel, scheme, line_start, line_end, piece),
                scheme=scheme,
                rel_path=rel,
                line_start=line_start,
                line_end=line_end,
                text=piece,
                **meta,
            ))
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def _structural_chunks(rel: str, lines: list[str], meta: dict, settings: Settings) -> list[Chunk]:
    blocks: list[tuple[str, list[str]]] = []
    heading, current = "", []
    for line in lines:
        if HEADING_RE.match(line):
            if current:
                blocks.append((heading, current))
            heading, current = line.strip(), []
        current.append(line)
    if current:
        blocks.append((heading, current))

    chunks: list[Chunk] = []
    line_no = 1
    for heading, block_lines in blocks:
        count = len(block_lines)
        text = "\n".join(block_lines)
        if text.strip():
            if len(text) <= settings.max_section_chars or count <= 1:
                body = text.strip()
                chunks.append(Chunk(
                    id=_chunk_id(rel, "structural", line_no, line_no + count - 1, body),
                    scheme="structural",
                    rel_path=rel,
                    line_start=line_no,
                    line_end=line_no + count - 1,
                    heading=heading,
                    text=body,
                    **meta,
                ))
            else:
                chunks.extend(_fixed_chunks(
                    rel,
                    block_lines,
                    text,
                    meta,
                    settings,
                    scheme="structural",
                    line_offset=line_no - 1,
                ))
        line_no += count
    return chunks


def _apply_section_metadata(chunks: list[Chunk], lines: list[str], base_url: str) -> None:
    sections: list[tuple[str, str]] = []
    heading = ""
    url = base_url
    for line in lines:
        match = HEADING_RE.match(line)
        if match:
            raw_title = match.group(2).strip()
            anchor_match = ANCHOR_RE.search(raw_title)
            anchor = anchor_match.group(1) if anchor_match else ""
            title = ANCHOR_RE.sub("", raw_title).strip()
            heading = f"{match.group(1)} {title}"
            url = f"{base_url.split('#')[0]}#{anchor}" if anchor else base_url
        sections.append((heading, url))
    for chunk in chunks:
        if not sections:
            continue
        index = min(max(chunk.line_start - 1, 0), len(sections) - 1)
        chunk.heading, chunk.url = sections[index]


def chunk_file(path: Path, rel: str, scheme: str, meta: dict, settings: Settings) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if scheme == "structural":
        chunks = _structural_chunks(rel, lines, meta, settings)
    else:
        chunks = _fixed_chunks(rel, lines, text, meta, settings, scheme=scheme)
    _apply_section_metadata(chunks, lines, meta.get("url", ""))
    if settings.object_descriptions:
        for chunk in chunks:
            chunk.embed_text = build_embed_text(chunk.text, settings)
    return chunks


def build_all_chunks(settings: Settings) -> list[Chunk]:
    from .ingest import load_manifest

    manifest = load_manifest(settings)
    chunks: list[Chunk] = []
    for path in md_files(settings.corpus_dir):
        rel = path.relative_to(settings.corpus_dir).as_posix()
        item = manifest.get(rel, {})
        meta = {
            "title": item.get("title", ""),
            "url": item.get("source_url", ""),
            "source_type": item.get("source_type", "docs"),
        }
        chunks += chunk_file(path, rel, "fixed", meta, settings)
        chunks += chunk_file(path, rel, "structural", meta, settings)
    return chunks
