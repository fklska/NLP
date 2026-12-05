from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from chonkie import MarkdownChef

DESCRIPTION_LIMIT = 1000
MAX_CHUNK_SIZE = 4096
CHUNK_OVERLAP = 512
FIRST_H1 = re.compile(r"^#[ \t]+(.+?)[ \t#]*$", re.MULTILINE)
HEADING = re.compile(r"^#{1,2}[ \t]+(.+?)[ \t#]*$", re.MULTILINE)
HTML_TABLE = re.compile(r"<table\b.*?</table>", re.DOTALL | re.IGNORECASE)
FORMULA = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
IMAGE_ALT = re.compile(r"\[?!\[([^\]]*)\]")
TABLE_MARKUP = re.compile(r"<[^>]+>|\||-{3,}|\*\*")
EXTRA_NEWLINES = re.compile(r"\n{3,}")
MINERU_OBJECT_TYPES = frozenset({"table", "equation", "code", "image", "chart"})


class LLM(Protocol):
    def invoke(self, prompt: str) -> Any: ...


@dataclass(slots=True)
class Document:
    content: str
    structured_content: dict[str, Any] | None = None
    title: str | None = None
    folder: str | None = None

    def __post_init__(self) -> None:
        if self.title is None:
            self.title = document_title(self.content, self.structured_content)

    @classmethod
    def from_mineru(cls, folder: str | Path) -> "Document":
        folder = Path(folder)
        structure = folder / "structured_content.json"
        return cls(
            (folder / "markdown.md").read_text(encoding="utf-8"),
            json.loads(structure.read_text(encoding="utf-8")) if structure.is_file() else None,
            folder=str(folder),
        )


@dataclass(slots=True)
class Chunk:
    content: str
    kind: str
    index: int
    section: str | None = None
    caption: str | None = None
    description: str | None = None
    language: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_embed(self) -> str:
        if self.kind == "text":
            return join(self.section, self.content)
        return self.description or self.content

    def to_llm(self) -> str:
        if self.kind == "text":
            return join(self.section, self.content)
        return join(self.caption, self.description)


@dataclass(slots=True)
class _Span:
    start: int
    end: int
    kind: str
    content: str
    language: str | None = None
    caption: str | None = None


@dataclass(slots=True)
class _Section:
    title: str | None
    start: int
    body_start: int
    end: int


@dataclass(slots=True)
class _Item:
    position: int
    chunk: Chunk


def join(*parts: str | None) -> str:
    return "\n\n".join(part for part in parts if part)


def document_title(markdown: str, structured_content: dict[str, Any] | None) -> str | None:
    title = (structured_content or {}).get("metadata", {}).get("document", {}).get("title")
    match = FIRST_H1.search(markdown)
    return title or (match.group(1).strip() if match else None)


def mineru_captions(structured_content: dict[str, Any] | None) -> dict[str, str]:
    captions = {}
    for page in (structured_content or {}).get("pages", []):
        for block in page.get("blocks", []):
            caption = " ".join(item.get("content", "").strip() for item in block.get("captions") or []).strip()
            if block.get("type") in MINERU_OBJECT_TYPES and caption:
                for key in (block.get("image_source"), block.get("content")):
                    if key:
                        captions[normalize(key)] = caption
    return captions


def chunk_markdown(
    text: str,
    structured_content: dict[str, Any] | None = None,
    llm: LLM | None = None,
    name: str | None = None,
) -> list[Chunk]:
    spans = _find_objects(text)
    captions = mineru_captions(structured_content)
    items: list[_Item] = []
    for section in _sections(mask(text, spans)):
        inner = [span for span in spans if section.start <= span.start < section.end]
        body, bounds = cut(text, section.body_start, section.end, inner)
        if body.strip():
            for start, piece in _plain_chunks(body):
                if content := clean(piece):
                    offset = start + len(piece) - len(piece.lstrip())
                    items.append(_Item(original_position(bounds, offset), Chunk(content, "text", 0, section.title)))
        for span in inner:
            items.append(_Item(span.start, _object_chunk(span, section.title, captions)))
    items.sort(key=lambda item: item.position)
    for index, item in enumerate(items):
        item.chunk.index = index
    if llm is not None:
        _describe(items, llm, name)
    return [item.chunk for item in items]


def _object_chunk(span: _Span, section: str | None, captions: dict[str, str]) -> Chunk:
    chunk = Chunk(
        span.content,
        span.kind,
        0,
        section,
        captions.get(normalize(span.content)) or span.caption,
        language=span.language,
    )
    chunk.meta = {"content": span.content}
    chunk.description = chunk.caption or _object_summary(chunk)
    return chunk


def _object_summary(chunk: Chunk) -> str:
    if chunk.kind == "table":
        return shorten(table_text(chunk.content))
    return shorten(chunk.content)


def _describe(items: list[_Item], llm: LLM, name: str | None = None) -> None:
    for item in items:
        chunk = item.chunk
        if chunk.kind == "text":
            continue
        response = llm.invoke(_description_request(chunk, name))
        description = getattr(response, "content", response)
        if isinstance(description, str) and description.strip():
            chunk.description = description.strip()


def _description_request(chunk: Chunk, name: str | None = None) -> str:
    content = "" if chunk.kind == "image" else chunk.content[:DESCRIPTION_LIMIT]
    fields = (
        ("Object type", chunk.kind),
        ("Section", chunk.section),
        ("Caption", chunk.caption),
        ("Source document", name),
        ("Object content", content),
    )
    text = "\n\n".join(f"{label}: {value}" for label, value in fields if value)
    source = f"Начни с фразы «Объект из документа “{name}”». " if name else ""
    instruction = (
        source
        + "Опиши только этот объект: что на нём изображено или что в нём указано. "
        "Не описывай документ в целом. 2–4 предложения, до 60 слов. Отвечай только описанием."
    )
    return f"{text}\n\n{instruction}"


def _find_objects(text: str) -> list[_Span]:
    parsed = MarkdownChef().parse(text + "\n")
    code = _resolve([_Span(b.start_index, min(b.end_index, len(text)), "code", b.content, language=b.language) for b in parsed.code])
    blocks = _resolve(code + _table_spans(parsed, text, code))
    return _resolve(blocks + _formula_spans(text, blocks) + _image_spans(parsed, text))


def _table_spans(parsed: Any, text: str, code: list[_Span]) -> list[_Span]:
    pipe = [_Span(t.start_index, min(t.end_index, len(text)), "table", t.content.strip()) for t in parsed.tables]
    html = [_Span(m.start(), m.end(), "table", m.group(0)) for m in HTML_TABLE.finditer(mask(text, code))]
    return pipe + html


def _formula_spans(text: str, blocks: list[_Span]) -> list[_Span]:
    return [_Span(m.start(), m.end(), "formula", m.group(1).strip()) for m in FORMULA.finditer(mask(text, blocks))]


def _image_spans(parsed: Any, text: str) -> list[_Span]:
    return [
        _Span(im.start_index, min(im.end_index, len(text)), "image", im.content, caption=_image_caption(text, im.start_index))
        for im in parsed.images
    ]


def _image_caption(text: str, start: int) -> str | None:
    match = IMAGE_ALT.match(text, start)
    caption = match.group(1).strip() if match else ""
    return caption or None


def mask(text: str, spans: list[_Span]) -> str:
    for span in spans:
        text = text[: span.start] + " " * (span.end - span.start) + text[span.end :]
    return text


def cut(text: str, start: int, end: int, spans: list[_Span]) -> tuple[str, list[tuple[int, int]]]:
    bounds, position = [], start
    for span in spans:
        bounds.append((position, max(position, span.start)))
        position = max(position, span.end)
    bounds.append((position, end))
    return "".join(text[a:b] for a, b in bounds), bounds


def original_position(bounds: list[tuple[int, int]], offset: int) -> int:
    for a, b in bounds:
        if offset < b - a:
            return a + offset
        offset -= b - a
    return bounds[-1][1]


def _plain_chunks(text: str) -> list[tuple[int, str]]:
    step = MAX_CHUNK_SIZE - CHUNK_OVERLAP
    return [(start, text[start : start + MAX_CHUNK_SIZE]) for start in range(0, len(text), step)]


def _resolve(spans: list[_Span]) -> list[_Span]:
    resolved: list[_Span] = []
    for span in sorted(spans, key=lambda item: (item.start, -item.end)):
        if not resolved or span.start >= resolved[-1].end:
            resolved.append(span)
    return resolved


def _sections(text: str) -> list[_Section]:
    headings = list(HEADING.finditer(text))
    starts = [match.start() for match in headings] + [len(text)]
    return [_Section(None, 0, 0, starts[0])] + [
        _Section(match.group(1).strip("*_ ") or None, match.start(), match.end(), end)
        for match, end in zip(headings, starts[1:], strict=True)
    ]


def clean(text: str) -> str:
    return EXTRA_NEWLINES.sub("\n\n", text).strip()


def normalize(text: str) -> str:
    return " ".join(text.split())


def shorten(text: str) -> str:
    return text if len(text) <= DESCRIPTION_LIMIT else text[:DESCRIPTION_LIMIT].rsplit(" ", 1)[0] + "…"


def table_text(table: str) -> str:
    return shorten(" ".join(TABLE_MARKUP.sub(" ", table).split()))
