from __future__ import annotations

import json
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate

from src.llm.agent_tools import TOOLS, execute_tool
from src.llm.baseline_rag import build_context, validate_against_context
from src.db.chunk_store import ReverseIndex, chunks_path, load_chunks
from src.utils.config import Settings, get_settings
from src.llm.chat import get_llm
from src.utils.schemas import Answer, RunRecord

SYSTEM_PROMPT = """Ты — агент, отвечающий на вопросы по документации PostgreSQL 17.
Инструменты:
- search_docs(query, k): векторный поиск по фрагментам корпуса.
- search_fulltext(query, k): полнотекстовый поиск BM25 по словам.
- grep_corpus(pattern, path, regex): поиск текста в Markdown-файлах (путь, строки).
- list_dir(path) и read_file(path, start_line, end_line): навигация по каталогам и чтение файлов.
Стратегия: выбирай инструмент под задачу; при нехватке сведений меняй способ поиска или уточняй запрос.
Бюджет: не более {max_calls} вызовов инструментов на вопрос.
В финальном ответе ссылайся в source_ids только на id фрагментов, которые вернули поисковые инструменты."""

FINAL_SYSTEM = """Ты — ассистент по документации PostgreSQL 17.
Ответь на вопрос, используя только предоставленные фрагменты.
Каждый фрагмент помечен [id=...]; в source_ids указывай только эти id.
Если источники подтверждают только часть ответа — статус partial и опиши, чего не хватает, в missing_info.
Если сведений нет — статус insufficient_context и короткий текст в answer.
Отвечай по-русски."""

FINAL_PROMPT = ChatPromptTemplate.from_messages(
    [("system", FINAL_SYSTEM), ("user", "Вопрос: {question}\n\nФрагменты:\n{context}")]
)


def _fallback_context(journal: list[dict], settings: Settings) -> tuple[str, list[str]]:
    rev = ReverseIndex(load_chunks(chunks_path(settings.index_dir)))
    blocks: list[str] = []
    ids: list[str] = []
    seen_paths: list[str] = []
    budget_each = max(settings.context_budget_chars // 2, 500)
    for step in journal:
        if step["tool"] != "read_file":
            continue
        path = step["args"].get("path") or ""
        if path in seen_paths:
            continue
        seen_paths.append(path)
        target = settings.corpus_dir / path
        if not target.is_file():
            continue
        rel = target.relative_to(settings.corpus_dir).as_posix()
        text = target.read_text(encoding="utf-8")[:budget_each]
        blocks.append(f"[file] {rel}\n{text}")
        n_lines = text.count("\n") + 1
        ids.extend(rev.ids_for_lines(rel, 1, n_lines, settings.chunking))
        if len(blocks) >= 2:
            break
    return "\n\n".join(blocks), list(dict.fromkeys(ids))


def run_agent(settings: Settings, question: str, max_calls: int | None = None, journal_path: Path | None = None) -> RunRecord:
    max_calls = max_calls or settings.agent_max_tool_calls
    llm = get_llm(settings)
    llm_tools = llm.bind_tools(TOOLS)
    messages = [SystemMessage(SYSTEM_PROMPT.format(max_calls=max_calls)), HumanMessage(question)]
    seen: dict[str, dict] = {}
    tool_counts: dict[str, int] = {}
    journal: list[dict] = []
    llm_calls = 0
    used = 0
    stop_reason = ""
    started = time.perf_counter()

    while True:
        resp = llm_tools.invoke(messages)
        llm_calls += 1
        messages.append(resp)
        calls = getattr(resp, "tool_calls", None) or []
        if not calls:
            stop_reason = stop_reason or "model_finished"
            break
        for tc in calls:
            if used >= max_calls:
                stop_reason = "limit_reached"
                break
            data = execute_tool(tc["name"], tc["args"], settings) or {"ok": False, "error": "инструмент не вернул результат"}
            used += 1
            tool_counts[tc["name"]] = tool_counts.get(tc["name"], 0) + 1
            for ch in data.get("chunks", []):
                seen.setdefault(ch["id"], ch)
            journal.append({
                "step": len(journal) + 1,
                "tool": tc["name"],
                "args": tc["args"],
                "assistant_note": (resp.content or "")[:300],
                "result_ids": [c["id"] for c in data.get("chunks", [])],
                "chunk_ids": data.get("chunk_ids", []),
                "ok": data.get("ok", True),
                "error": data.get("error", ""),
            })
            messages.append(ToolMessage(
                content=json.dumps(data, ensure_ascii=False)[: settings.tool_result_max_chars],
                tool_call_id=tc["id"],
            ))
        if stop_reason == "limit_reached":
            break

    context, context_ids = build_context(list(seen.values()), settings.context_budget_chars)
    if not context:
        context, context_ids = _fallback_context(journal, settings)

    final_llm_calls = 0
    if not context:
        answer = Answer(
            answer="Поиск по корпусу не вернул фрагментов, подтверждающих ответ.",
            status="insufficient_context",
            source_ids=[],
            missing_info="Инструменты не нашли подходящих фрагментов.",
        )
        validation = {"ok": True, "unknown_ids": [], "notes": "пустая выдача инструментов, финальный LLM не вызывался"}
    else:
        chain = FINAL_PROMPT | get_llm(settings).with_structured_output(Answer, method="json_schema")
        final_llm_calls = 1
        try:
            answer = chain.invoke({"question": question, "context": context})
        except Exception as exc:
            answer = Answer(
                answer="Не удалось получить структурированный ответ.",
                status="insufficient_context",
                source_ids=[],
                missing_info=str(exc)[:300],
            )
        answer, validation = validate_against_context(answer, context_ids)

    elapsed = time.perf_counter() - started
    record = RunRecord(
        question=question,
        mode="agent",
        scheme=settings.chunking,
        status=answer.status,
        answer=answer.answer,
        source_ids=answer.source_ids,
        context_ids=context_ids,
        validation=validation,
        elapsed_s=round(elapsed, 2),
        llm_calls=llm_calls + final_llm_calls,
        tool_calls=tool_counts,
        stop_reason=stop_reason or "model_finished",
    )
    if journal_path:
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        journal_path.write_text(json.dumps(
            {"question": question, "max_tool_calls": max_calls, "stop_reason": record.stop_reason,
             "steps": journal, "record": record.model_dump()},
            ensure_ascii=False, indent=2), encoding="utf-8")
    return record