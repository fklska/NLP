from __future__ import annotations

import json
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from src.llm.agent_tools import TOOLS, execute_tool, serialize_tool_result
from src.llm.baseline_rag import _error_answer, build_context, build_source_refs, validate_against_context
from src.utils.config import Settings
from src.llm.chat import get_llm
from src.utils.schemas import Answer, RunRecord

SYSTEM_PROMPT = """Ты — агент, отвечающий на вопросы по документации PostgreSQL 17.
Инструменты:
- search_docs(query): векторный поиск с тем же k, что в базовом RAG.
- search_fulltext(query, k): полнотекстовый поиск BM25 по словам.
- grep_corpus(pattern, path, regex): буквальный или regex-поиск с ограничением пути.
- list_dir(path) и read_file(path, start_line, end_line): навигация и чтение файлов.
Выбирай инструмент под задачу; при нехватке сведений меняй способ поиска или уточняй запрос.
Перед вызовом кратко объясняй, что проверяешь. После результата используй его при следующем выборе.
Имя файла в списке каталога не подтверждает факт: прочитай содержимое или выполни поиск.
Бюджет: не более {max_calls} вызовов инструментов на вопрос.
Финальный ответ будет построен отдельно только из фрагментов, связанных с результатами инструментов."""

FINAL_SYSTEM = """Ты — ассистент по документации PostgreSQL 17.
Ответь на вопрос, используя только предоставленные фрагменты.
Каждый фрагмент помечен [id=...]; в source_ids указывай только эти id.
Если источники подтверждают только часть ответа — статус partial и опиши, чего не хватает, в missing_info.
Если сведений нет — статус insufficient_context и короткий текст в answer.
Отвечай по-русски."""

FINAL_PROMPT = ChatPromptTemplate.from_messages(
    [("system", FINAL_SYSTEM), ("user", "Вопрос: {question}\n\nФрагменты:\n{context}")]
)


def _note(content) -> str:
    if not content:
        return ""
    if isinstance(content, str):
        return content[:500]
    return json.dumps(content, ensure_ascii=False)[:500]


def _locations(data: dict) -> list[dict]:
    locations = [
        {"rel_path": match["rel_path"], "line_start": match["line"], "line_end": match["line"]}
        for match in data.get("matches", [])
    ]
    if data.get("rel_path") and data.get("lines"):
        start, end = data["lines"].split("-", 1)
        locations.append({"rel_path": data["rel_path"], "line_start": int(start), "line_end": int(end)})
    return locations


def run_agent(
    settings: Settings,
    question: str,
    max_calls: int | None = None,
    journal_path: Path | None = None,
    question_id: str = "",
) -> RunRecord:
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
    error_stage = ""
    error = ""
    started = time.perf_counter()

    while True:
        try:
            response = llm_tools.invoke(messages)
            llm_calls += 1
        except Exception as exc:
            stop_reason = "llm_error"
            error_stage = "llm"
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
            break
        messages.append(response)
        calls = getattr(response, "tool_calls", None) or []
        if not calls:
            stop_reason = stop_reason or "model_finished"
            break
        for call in calls:
            if used >= max_calls:
                stop_reason = "limit_reached"
                break
            data = execute_tool(call["name"], call["args"], settings) or {"ok": False, "error": "инструмент не вернул результат"}
            used += 1
            tool_counts[call["name"]] = tool_counts.get(call["name"], 0) + 1
            for chunk in data.get("chunks", []):
                seen.setdefault(chunk["id"], chunk)
            journal.append({
                "step": len(journal) + 1,
                "tool": call["name"],
                "args": call["args"],
                "assistant_note": _note(response.content),
                "result_ids": [chunk["id"] for chunk in data.get("chunks", [])],
                "locations": _locations(data),
                "ok": data.get("ok", True),
                "error": data.get("error", ""),
                "truncated": data.get("truncated", False),
            })
            messages.append(ToolMessage(
                content=serialize_tool_result(data, settings.tool_result_max_chars),
                tool_call_id=call["id"],
            ))
        if stop_reason == "limit_reached":
            break

    for index, step in enumerate(journal):
        if index + 1 < len(journal):
            step["next_tool"] = journal[index + 1]["tool"]
            step["next_args"] = journal[index + 1]["args"]
        else:
            step["next_tool"] = "finish"
            step["next_args"] = {}

    items = list(seen.values())
    context, context_ids = build_context(items, settings.context_budget_chars)
    final_llm_calls = 0
    if not context:
        answer = Answer(
            answer="Поиск по корпусу не вернул фрагментов, подтверждающих ответ.",
            status="insufficient_context",
            source_ids=[],
            missing_info=error or "Инструменты не нашли подходящих фрагментов.",
        )
        validation = {"ok": not error, "unknown_ids": [], "notes": "пустая выдача инструментов, финальный LLM не вызывался"}
    else:
        chain = FINAL_PROMPT | get_llm(settings).with_structured_output(Answer, method="json_schema")
        final_llm_calls = 1
        try:
            answer = chain.invoke({"question": question, "context": context})
        except ValidationError as exc:
            answer = _error_answer("validation", exc)
            error_stage = "validation"
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
            stop_reason = "validation_error"
        except Exception as exc:
            answer = _error_answer("llm", exc)
            error_stage = "llm"
            error = f"{type(exc).__name__}: {str(exc)[:300]}"
            stop_reason = "llm_error"
        answer, validation = validate_against_context(answer, context_ids)
        if error_stage:
            validation["ok"] = False
            validation["error_stage"] = error_stage

    record = RunRecord(
        question_id=question_id,
        question=question,
        mode="agent",
        scheme=settings.chunking,
        status=answer.status,
        answer=answer.answer,
        missing_info=answer.missing_info,
        source_ids=answer.source_ids,
        sources=build_source_refs(answer.source_ids, items),
        retrieved_ids=list(seen),
        context_ids=context_ids,
        validation=validation,
        elapsed_s=round(time.perf_counter() - started, 2),
        llm_calls=llm_calls + final_llm_calls,
        tool_calls=tool_counts,
        stop_reason=stop_reason or "model_finished",
        error_stage=error_stage,
        error=error,
    )
    if journal_path:
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        journal_path.write_text(json.dumps(
            {
                "question_id": question_id,
                "question": question,
                "max_tool_calls": max_calls,
                "stop_reason": record.stop_reason,
                "steps": journal,
                "record": record.model_dump(),
            },
            ensure_ascii=False,
            indent=2,
        ), encoding="utf-8")
    return record
