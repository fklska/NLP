from __future__ import annotations

import hashlib
import re

from pydantic import BaseModel, Field

from src.llm.chat import get_llm
from src.utils.config import Settings

OBJECT_RE = re.compile(
    r"```.*?```|!\[[^\]]*\]\([^)]*\)|\$\$.*?\$\$|(?:^\|.*\|\s*$\n?)+",
    re.M | re.S,
)


class _Descriptions(BaseModel):
    descriptions: list[str] = Field(default_factory=list)


def _kind(block: str) -> str:
    for prefix, kind in (("```", "code"), ("![", "image"), ("$$", "formula"), ("|", "table")):
        if block.startswith(prefix):
            return kind
    return "object"


def _cache_file(settings: Settings, kind: str, block: str):
    key = hashlib.md5(f"{kind}|{block}".encode("utf-8")).hexdigest()[:16]
    return settings.index_dir / "obj_desc_cache" / f"{key}.txt"


def build_embed_text(text: str, settings: Settings) -> str:
    spans = [(m.group(0), m.start(), m.end()) for m in OBJECT_RE.finditer(text) if m.group(0).strip()]
    if not spans:
        return ""
    descs: dict[int, str] = {}
    missing: list[int] = []
    for i, (block, _, _) in enumerate(spans):
        cf = _cache_file(settings, _kind(block), block)
        if cf.exists():
            descs[i] = cf.read_text(encoding="utf-8").strip()
        else:
            missing.append(i)
    if missing:
        try:
            llm = get_llm(settings).with_structured_output(_Descriptions, method="json_schema")
            listing = "\n\n".join(
                f"{i}. [{_kind(spans[i][0])}] {spans[i][0][:1200]}" for i in missing
            )
            resp = llm.invoke(
                "Для каждого фрагмента документации (таблица, код, формула или изображение) напиши "
                "короткое описание (1-2 предложения) для семантического поиска: тип, назначение, "
                "ключевые термины и данные. Нумерация описаний совпадает с нумерацией фрагментов.\n\n"
                + listing
            )
            for i, desc in zip(missing, resp.descriptions):
                descs[i] = desc.strip()
                cf = _cache_file(settings, _kind(spans[i][0]), spans[i][0])
                cf.parent.mkdir(parents=True, exist_ok=True)
                cf.write_text(desc.strip(), encoding="utf-8")
        except Exception:
            descs = {}
    if len(descs) != len(spans):
        return ""
    parts: list[str] = []
    prev = 0
    for i, (_, start, end) in enumerate(spans):
        parts.append(text[prev:start])
        parts.append(f"[{_kind(spans[i][0])}: {descs[i]}]")
        prev = end
    parts.append(text[prev:])
    return "".join(parts)