from __future__ import annotations

import time

from langchain_core.prompts import ChatPromptTemplate

from src.utils.config import Settings
from src.llm.chat import get_llm
from src.db.retrieval import vector_search
from src.utils.schemas import Answer, RunRecord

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
    for it in items:
        block = f"[id={it['id']}] {it['rel_path']} L{it['line_start']}-{it['line_end']} {it.get('heading', '')}\n{it['text']}\n"
        if total + len(block) > budget:
            if parts:
                break
            block = block[:budget]
        parts.append(block)
        ids.append(it["id"])
        total += len(block)
    return "\n".join(parts), ids


def validate_against_context(answer: Answer, allowed: list[str]) -> tuple[Answer, dict]:
    unknown = [s for s in answer.source_ids if s not in allowed]
    kept = [s for s in answer.source_ids if s in allowed]
    notes: list[str] = []
    if unknown:
        answer.source_ids = kept
        notes.append(f"убраны id, не переданные в контекст: {unknown}")
    if answer.status in ("answered", "partial") and not kept:
        answer.status = "insufficient_context"
        answer.missing_info = (answer.missing_info + " Ссылки не подтверждены контекстом.").strip()
        notes.append("статус понижен до insufficient_context")
    return answer, {"ok": not unknown, "unknown_ids": unknown, "notes": "; ".join(notes)}


def run_baseline(settings: Settings, question: str, k: int | None = None, scheme: str | None = None) -> RunRecord:
    started = time.perf_counter()
    chunks = vector_search(settings, question, k=k, scheme=scheme)
    context, context_ids = build_context([c.model_dump() for c in chunks], settings.context_budget_chars)
    llm_calls = 0
    if not chunks:
        answer = Answer(
            answer="В корпусе не найдено фрагментов по этому вопросу.",
            status="insufficient_context",
            source_ids=[],
            missing_info="Пустая выдача векторного поиска.",
        )
        validation = {"ok": True, "unknown_ids": [], "notes": "пустая выдача, LLM не вызывался"}
    else:
        chain = PROMPT | get_llm(settings).with_structured_output(Answer, method="json_schema")
        llm_calls = 1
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
    return RunRecord(
        question=question,
        mode="baseline",
        scheme=scheme or settings.chunking,
        status=answer.status,
        answer=answer.answer,
        source_ids=answer.source_ids,
        context_ids=context_ids,
        validation=validation,
        elapsed_s=round(elapsed, 2),
        llm_calls=llm_calls,
        tool_calls={},
        stop_reason="finished" if chunks else "empty_retrieval",
    )