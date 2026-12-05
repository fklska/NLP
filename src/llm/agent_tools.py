from __future__ import annotations

import json
import re

from langchain_core.tools import tool

from src.db.chunk_store import ReverseIndex, chunks_path, load_chunks
from src.utils.config import Settings, get_settings
from src.db.fts_index import search as fts_search
from src.db.retrieval import vector_search as qdrant_search
from src.utils.schemas import Chunk


def _reverse(settings: Settings) -> ReverseIndex:
    return ReverseIndex(load_chunks(chunks_path(settings.index_dir)))


def _resolve(settings: Settings, rel: str):
    root = settings.corpus_dir.resolve()
    target = (root / (rel or ".")).resolve()
    if target != root and root not in target.parents:
        return None
    return target


def _chunk_dict(chunk: Chunk) -> dict:
    data = chunk.model_dump()
    data.pop("embed_text", None)
    if "score" in data:
        data["score"] = round(data["score"], 4)
    return data


def _bounded_k(args: dict, settings: Settings) -> int:
    requested = int(args.get("k") or settings.top_k)
    return max(1, min(requested, settings.top_k))


def _search_docs(args: dict, settings: Settings) -> dict:
    query = (args.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "пустой запрос"}
    chunks = qdrant_search(settings, query, k=settings.top_k, scheme=settings.chunking)
    return {"ok": True, "k": settings.top_k, "chunks": [_chunk_dict(chunk) for chunk in chunks]}


def _search_fulltext(args: dict, settings: Settings) -> dict:
    query = (args.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "пустой запрос"}
    k = _bounded_k(args, settings)
    chunks = fts_search(settings, query, k, settings.chunking)
    return {"ok": True, "k": k, "chunks": [_chunk_dict(chunk) for chunk in chunks]}


def _grep_corpus(args: dict, settings: Settings) -> dict:
    pattern = args.get("pattern") or ""
    if not pattern:
        return {"ok": False, "error": "пустой шаблон"}
    try:
        regex = re.compile(pattern if args.get("regex", False) else re.escape(pattern))
    except re.error as exc:
        return {"ok": False, "error": f"ошибка шаблона: {exc}"}
    root = settings.corpus_dir.resolve()
    target = _resolve(settings, args.get("path") or ".")
    if target is None or not target.exists():
        return {"ok": False, "error": "путь не найден или вне корпуса"}
    if target.is_file() and target.suffix != ".md":
        return {"ok": False, "error": "grep поддерживает только Markdown-файлы"}
    files = [target] if target.is_file() else sorted(path for path in target.rglob("*.md") if path.is_file())
    max_results = max(1, min(int(args.get("max_results") or settings.grep_max_results), settings.grep_max_results))
    matches: list[dict] = []
    reverse = _reverse(settings)
    truncated = False
    for path in files:
        rel = path.relative_to(root).as_posix()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            return {"ok": False, "error": f"ошибка чтения {rel}: {exc}"}
        for line_number, line in enumerate(lines, start=1):
            if not regex.search(line):
                continue
            if len(matches) >= max_results:
                truncated = True
                break
            matches.append({
                "rel_path": rel,
                "line": line_number,
                "text": line.strip()[:200],
                "chunk_ids": reverse.ids_for_lines(rel, line_number, line_number, settings.chunking),
            })
        if truncated:
            break
    evidence: dict[str, dict] = {}
    for match in matches:
        for chunk_id in match["chunk_ids"]:
            chunk = reverse.by_id.get(chunk_id)
            if chunk:
                evidence[chunk_id] = _chunk_dict(chunk)
    return {
        "ok": True,
        "pattern": pattern,
        "path": args.get("path") or ".",
        "regex": bool(args.get("regex", False)),
        "matches": matches,
        "chunks": list(evidence.values()),
        "truncated": truncated,
    }


def _list_dir(args: dict, settings: Settings) -> dict:
    root = settings.corpus_dir.resolve()
    target = _resolve(settings, args.get("path") or ".")
    if target is None or not target.exists():
        return {"ok": False, "error": "путь не найден или вне корпуса"}
    if not target.is_dir():
        return {"ok": False, "error": "это не каталог"}
    paths = sorted(target.iterdir(), key=lambda path: (path.is_file(), path.name.lower()))
    entries = [{"name": path.name, "type": "file" if path.is_file() else "dir"} for path in paths]
    limit = max(settings.list_dir_max_entries, 1)
    return {
        "ok": True,
        "path": args.get("path") or ".",
        "rel": target.relative_to(root).as_posix(),
        "entries": entries[:limit],
        "total_entries": len(entries),
        "truncated": len(entries) > limit,
    }


def _read_file(args: dict, settings: Settings) -> dict:
    root = settings.corpus_dir.resolve()
    target = _resolve(settings, args.get("path") or "")
    if target is None or not target.exists() or not target.is_file():
        return {"ok": False, "error": "файл не найден или вне корпуса"}
    rel = target.relative_to(root).as_posix()
    lines = target.read_text(encoding="utf-8").splitlines()
    if not lines:
        return {"ok": True, "rel_path": rel, "lines": "0-0", "content": "", "chunks": [], "chunk_ids": [], "truncated": False}
    start = max(int(args.get("start_line") or 1), 1)
    end = min(int(args.get("end_line") or len(lines)), len(lines))
    if start > end:
        return {"ok": False, "error": "некорректный диапазон строк"}
    max_chars = max(settings.read_file_max_chars, 1)
    selected: list[str] = []
    size = 0
    actual_end = start - 1
    for line_number in range(start, end + 1):
        line = f"{line_number}: {lines[line_number - 1]}"
        extra = len(line) + (1 if selected else 0)
        if selected and size + extra > max_chars:
            break
        if not selected and extra > max_chars:
            line = line[:max_chars]
            extra = len(line)
        selected.append(line)
        size += extra
        actual_end = line_number
        if size >= max_chars:
            break
    reverse = _reverse(settings)
    evidence = reverse.chunks_for_lines(rel, start, actual_end, settings.chunking)
    return {
        "ok": True,
        "rel_path": rel,
        "lines": f"{start}-{actual_end}",
        "requested_lines": f"{start}-{end}",
        "content": "\n".join(selected),
        "chunks": [_chunk_dict(chunk) for chunk in evidence],
        "chunk_ids": [chunk.id for chunk in evidence],
        "truncated": actual_end < end or len("\n".join(selected)) < len("\n".join(f"{i}: {lines[i - 1]}" for i in range(start, actual_end + 1))),
    }


def serialize_tool_result(data: dict, max_chars: int) -> str:
    raw = json.dumps(data, ensure_ascii=False)
    if len(raw) <= max_chars:
        return raw
    payload = json.loads(raw)
    payload["truncated"] = True
    if isinstance(payload.get("content"), str):
        payload["content"] = payload["content"][: max_chars // 3]
    if isinstance(payload.get("chunks"), list):
        payload["chunks"] = payload["chunks"][:2]
        for chunk in payload["chunks"]:
            if isinstance(chunk, dict) and isinstance(chunk.get("text"), str):
                chunk["text"] = chunk["text"][:400]
    if isinstance(payload.get("matches"), list):
        payload["matches"] = payload["matches"][:5]
    if isinstance(payload.get("entries"), list):
        payload["entries"] = payload["entries"][:10]
    encoded = json.dumps(payload, ensure_ascii=False)
    if len(encoded) <= max_chars:
        return encoded
    minimal = {
        "ok": data.get("ok", True),
        "truncated": True,
        "error": data.get("error", "")[:200],
        "result_ids": [item.get("id") for item in data.get("chunks", [])[:6]],
    }
    return json.dumps(minimal, ensure_ascii=False)


_IMPL = {
    "search_docs": _search_docs,
    "search_fulltext": _search_fulltext,
    "grep_corpus": _grep_corpus,
    "list_dir": _list_dir,
    "read_file": _read_file,
}

TOOL_NAMES = list(_IMPL)


def execute_tool(name: str, args: dict, settings: Settings | None = None) -> dict:
    settings = settings or get_settings()
    function = _IMPL.get(name)
    if function is None:
        return {"ok": False, "error": f"неизвестный инструмент: {name}"}
    try:
        return function(args or {}, settings)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@tool
def search_docs(query: str) -> str:
    """Векторный поиск top-k по корпусу PostgreSQL. k совпадает с базовым RAG. Возвращает ID, URL, путь, строки и текст."""
    settings = get_settings()
    return serialize_tool_result(execute_tool("search_docs", {"query": query}, settings), settings.tool_result_max_chars)


@tool
def search_fulltext(query: str, k: int = 6) -> str:
    """Полнотекстовый поиск BM25 по словам запроса. Подходит для предметных терминов."""
    settings = get_settings()
    return serialize_tool_result(execute_tool("search_fulltext", {"query": query, "k": k}, settings), settings.tool_result_max_chars)


@tool
def grep_corpus(pattern: str, path: str = ".", regex: bool = False) -> str:
    """Ищет буквальное совпадение или regex в Markdown. Можно ограничить файлом или каталогом через path."""
    settings = get_settings()
    return serialize_tool_result(execute_tool("grep_corpus", {"pattern": pattern, "path": path, "regex": regex}, settings), settings.tool_result_max_chars)


@tool
def list_dir(path: str = ".") -> str:
    """Показывает содержимое каталога корпуса. Имя файла само по себе не подтверждает факт."""
    settings = get_settings()
    return serialize_tool_result(execute_tool("list_dir", {"path": path}, settings), settings.tool_result_max_chars)


@tool
def read_file(path: str, start_line: int = 1, end_line: int = 0) -> str:
    """Читает Markdown-файл или диапазон строк и возвращает связанные ID фрагментов."""
    settings = get_settings()
    return serialize_tool_result(execute_tool("read_file", {"path": path, "start_line": start_line, "end_line": end_line}, settings), settings.tool_result_max_chars)


TOOLS = [search_docs, search_fulltext, grep_corpus, list_dir, read_file]
