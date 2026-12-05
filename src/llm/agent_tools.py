from __future__ import annotations

import json
import re

from langchain_core.tools import tool

from src.db.chunk_store import ReverseIndex, chunks_path, load_chunks
from src.utils.config import Settings, get_settings
from src.db.fts_index import search as fts_search
from src.db.retrieval import vector_search as qdrant_search


def _reverse(settings: Settings) -> ReverseIndex:
    return ReverseIndex(load_chunks(chunks_path(settings.index_dir)))


def _resolve(settings: Settings, rel: str):
    root = settings.corpus_dir.resolve()
    target = (root / (rel or ".")).resolve()
    if target != root and root not in target.parents:
        return None
    return target


def _search_docs(args: dict, settings: Settings) -> dict:
    query = (args.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "пустой запрос"}
    k = int(args.get("k") or settings.top_k)
    chunks = qdrant_search(settings, query, k=k, scheme=settings.chunking)
    return {
        "ok": True,
        "chunks": [
            {"id": c.id, "rel_path": c.rel_path, "line_start": c.line_start, "line_end": c.line_end,
             "score": round(c.score, 4), "text": c.text}
            for c in chunks
        ],
    }


def _search_fulltext(args: dict, settings: Settings) -> dict:
    query = (args.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "пустой запрос"}
    k = int(args.get("k") or settings.top_k)
    chunks = fts_search(settings, query, k, settings.chunking)
    return {
        "ok": True,
        "chunks": [
            {"id": c.id, "rel_path": c.rel_path, "line_start": c.line_start, "line_end": c.line_end,
             "score": round(c.score, 3), "text": c.text}
            for c in chunks
        ],
    }


def _grep_corpus(args: dict, settings: Settings) -> dict:
    pattern = args.get("pattern") or ""
    if not pattern:
        return {"ok": False, "error": "пустой шаблон"}
    use_regex = bool(args.get("regex", False))
    try:
        rx = re.compile(pattern) if use_regex else re.compile(re.escape(pattern))
    except re.error as exc:
        return {"ok": False, "error": f"ошибка шаблона: {exc}"}
    root = settings.corpus_dir
    files = sorted(p for p in root.rglob("*.md") if p.is_file())
    max_res = int(args.get("max_results") or settings.grep_max_results)
    matches: list[dict] = []
    rev = _reverse(settings)
    for path in files:
        rel = path.relative_to(root).as_posix()
        try:
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if rx.search(line):
                    matches.append({
                        "rel_path": rel,
                        "line": i,
                        "text": line.strip()[:200],
                        "chunk_ids": rev.ids_for_lines(rel, i, i, settings.chunking),
                    })
                    if len(matches) >= max_res:
                        break
        except OSError:
            continue
        if len(matches) >= max_res:
            break
    return {"ok": True, "pattern": pattern, "regex": use_regex, "matches": matches, "truncated": len(matches) >= max_res}


def _list_dir(args: dict, settings: Settings) -> dict:
    root = settings.corpus_dir.resolve()
    target = _resolve(settings, args.get("path") or ".")
    if target is None or not target.exists():
        return {"ok": False, "error": "путь не найден или вне корпуса"}
    if not target.is_dir():
        return {"ok": False, "error": "это не каталог"}
    entries = []
    for p in sorted(target.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
        entries.append({"name": p.name, "type": "file" if p.is_file() else "dir"})
    return {"ok": True, "path": (args.get("path") or "."), "rel": target.relative_to(root).as_posix(), "entries": entries}


def _read_file(args: dict, settings: Settings) -> dict:
    root = settings.corpus_dir.resolve()
    target = _resolve(settings, args.get("path") or "")
    if target is None or not target.exists() or not target.is_file():
        return {"ok": False, "error": "файл не найден или вне корпуса"}
    rel = target.relative_to(root).as_posix()
    lines = target.read_text(encoding="utf-8").splitlines()
    start = max(int(args.get("start_line") or 1), 1)
    end = min(int(args.get("end_line") or len(lines)), len(lines))
    body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
    max_chars = settings.read_file_max_chars
    truncated = len(body) > max_chars
    if truncated:
        body = body[:max_chars]
    rev = _reverse(settings)
    return {
        "ok": True,
        "rel_path": rel,
        "lines": f"{start}-{end}",
        "content": body,
        "truncated": truncated,
        "chunk_ids": rev.ids_for_lines(rel, start, end, settings.chunking),
    }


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
    fn = _IMPL.get(name)
    if fn is None:
        return {"ok": False, "error": f"неизвестный инструмент: {name}"}
    try:
        return fn(args or {}, settings)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@tool
def search_docs(query: str, k: int = 6) -> str:
    """Векторный поиск по корпусу документации PostgreSQL. Возвращает фрагменты, ранжированные по близости эмбеддингов, с id, путём и строками."""
    return json.dumps(execute_tool("search_docs", {"query": query, "k": k}), ensure_ascii=False)


@tool
def search_fulltext(query: str, k: int = 6) -> str:
    """Полнотекстовый поиск BM25 по словам запроса. Подходит для запросов с несколькими предметными терминами."""
    return json.dumps(execute_tool("search_fulltext", {"query": query, "k": k}), ensure_ascii=False)


@tool
def grep_corpus(pattern: str, path: str = ".", regex: bool = False) -> str:
    """Поиск буквального совпадения или регулярного выражения в Markdown-файлах корпуса. Возвращает путь, номер строки и совпавший текст."""
    return json.dumps(execute_tool("grep_corpus", {"pattern": pattern, "path": path, "regex": regex}), ensure_ascii=False)


@tool
def list_dir(path: str = ".") -> str:
    """Показывает содержимое каталога корпуса (поддерево docs/)."""
    return json.dumps(execute_tool("list_dir", {"path": path}), ensure_ascii=False)


@tool
def read_file(path: str, start_line: int = 1, end_line: int = 0) -> str:
    """Читает файл корпуса целиком или диапазон строк [start_line, end_line] (0 = до конца)."""
    return json.dumps(execute_tool("read_file", {"path": path, "start_line": start_line, "end_line": end_line}), ensure_ascii=False)


TOOLS = [search_docs, search_fulltext, grep_corpus, list_dir, read_file]