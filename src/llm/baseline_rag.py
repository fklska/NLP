from __future__ import annotations

import time

from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from src.utils.config import Settings
from src.llm.chat import get_llm
from src.db.retrieval import vector_search
from src.utils.schemas import Answer, RunRecord, SourceRef

SYSTEM_PROMPT = """Ты — ассистент по документации PostgreSQL 17.
Отвечай на вопрос, используя только фрагменты из контекста.
Каждый фрагмент помечен [id=...]; в source_ids указывай только эти id.
Если источники подтверждают только часть ответа — статус partial и опиши, чего не хватает, в missing_info.
Если сведений в контексте нет — статус insufficient_context и короткий текст в answer.
Отвечай по-русски."""

PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("user", "Вопрос: {question}\n\nКонтекст:\n{context}")]
)


def build_context(items: list[dict], budget: int) -> tuple[str, list[str]]:
    parts: list[str] = []
    ids: list[str] = []
    total = 0
    for item in items:
        block = (
            f"[id={item['id']}] {item['rel_path']} L{item['line_start']}-{item['line_end']} "
            f"{item.get('heading', '')}\n{item['text']}\n"
        )
        if total + len(block) > budget:
            if parts:
                break
            block = block[:budget]
        parts.append(block)
        ids.append(item["id"])
        total += len(block)
    return "\n".join(parts), ids


def validate_against_context(answer: Answer, allowed: list[str]) -> tuple[Answer, dict]:
    unknown = [source for source in answer.source_ids if source not in allowed]
    kept = [source for source in answer.source_ids if source in allowed]
    notes: list[str] = []
    if unknown:
        answer.source_ids = kept
        notes.append(f"убраны id, не переданные в контекст: {unknown}")
    if answer.status in ("answered", "partial") and not kept:
        answer.status = "insufficient_context"
        answer.missing_info = (answer.missing_info + " Ссылки не подтверждены контекстом.").strip()
        notes.append("статус понижен до insufficient_context")
    return answer, {"ok": not unknown, "unknown_ids": unknown, "notes": "; ".join(notes)}


def build_source_refs(source_ids: list[str], items: list[dict]) -> list[SourceRef]:
    by_id = {item["id"]: item for item in items}
    refs = []
    for source_id in source_ids:
        item = by_id.get(source_id)
        if item:
            refs.append(SourceRef(
                id=source_id,
                url=item.get("url", ""),
                rel_path=item["rel_path"],
                line_start=item["line_start"],
                line_end=item["line_end"],
                title=item.get("title", ""),
            ))
    return refs


def _error_answer(stage: str, exc: Exception) -> Answer:
    text = "Ошибка валидации структурированного ответа." if stage == "validation" else "Не удалось получить ответ модели."
    return Answer(
        answer=text,
        status="insufficient_context",
        source_ids=[],
        missing_info=f"{type(exc).__name__}: {str(exc)[:300]}",
    )


def run_baseline(
    settings: Settings,
    question: str,
    k: int | None = None,
    scheme: str | None = None,
    question_id: str = "",
) -> RunRecord:
    started = time.perf_counter()
    chunks = []
    retrieval_error = ""
    try:
        chunks = vector_search(settings, question, k=k, scheme=scheme)
    except Exception as exc:
        retrieval_error = f"{type(exc).__name__}: {str(exc)[:300]}"
    items = [chunk.model_dump() for chunk in chunks]
    context, context_ids = build_context(items, settings.context_budget_chars)
    llm_calls = 0
    error_stage = ""
    error = ""
    stop_reason = "finished"
    if retrieval_error:
        answer = Answer(
            answer="Векторный поиск завершился ошибкой.",
            status="insufficient_context",
            source_ids=[],
            missing_info=retrieval_error,
        )
        validation = {"ok": False, "unknown_ids": [], "notes": "ошибка поиска, LLM не вызывался"}
        error_stage = "retrieval"
        error = retrieval_error
        stop_reason = "retrieval_error"
    elif not chunks:
        answer = Answer(
            answer="В корпусе не найдено фрагментов по этому вопросу.",
            status="insufficient_context",
            source_ids=[],
            missing_info="Пустая выдача векторного поиска.",
        )
        validation = {"ok": True, "unknown_ids": [], "notes": "пустая выдача, LLM не вызывался"}
        stop_reason = "empty_retrieval"
    else:
        chain = PROMPT | get_llm(settings).with_structured_output(Answer, method="json_schema")
        llm_calls = 1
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
    return RunRecord(
        question_id=question_id,
        question=question,
        mode="baseline",
        scheme=scheme or settings.chunking,
        status=answer.status,
        answer=answer.answer,
        missing_info=answer.missing_info,
        source_ids=answer.source_ids,
        sources=build_source_refs(answer.source_ids, items),
        retrieved_ids=[chunk.id for chunk in chunks],
        context_ids=context_ids,
        validation=validation,
        elapsed_s=round(time.perf_counter() - started, 2),
        llm_calls=llm_calls,
        tool_calls={},
        stop_reason=stop_reason,
        error_stage=error_stage,
        error=error,
    )
