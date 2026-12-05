from __future__ import annotations

import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.llm.agent import run_agent
from src.llm.baseline_rag import run_baseline
from src.utils.config import Settings, get_settings
from src.utils.schemas import RunRecord


def load_questions(settings: Settings) -> list[dict]:
    return json.loads(settings.questions_file.read_text(encoding="utf-8"))


def _stats(records: list[RunRecord]) -> dict:
    statuses = Counter(r.status for r in records)
    elapsed = [r.elapsed_s for r in records]
    tools = Counter()
    for r in records:
        for name, n in r.tool_calls.items():
            tools[name] += n
    with_refs = sum(1 for r in records if r.status in ("answered", "partial") and r.source_ids)
    return {
        "counts": dict(statuses),
        "median_elapsed_s": round(statistics.median(elapsed), 2) if elapsed else 0,
        "avg_llm_calls": round(sum(r.llm_calls for r in records) / len(records), 2) if records else 0,
        "tool_calls": dict(tools),
        "answers_with_refs": with_refs,
        "total": len(records),
    }


def _tool_sequence(record: RunRecord) -> str:
    return ", ".join(f"{k}x{v}" for k, v in record.tool_calls.items()) or "—"


def write_report(settings: Settings, questions: list[dict], baseline: list[RunRecord], agent: list[RunRecord]) -> Path:
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    sb, sa = _stats(baseline), _stats(agent)
    lines = [
        f"# Сравнение базового RAG и агентского RAG",
        f"",
        f"Сгенерировано: {datetime.now().isoformat(timespec='seconds')}",
        f"Модель генерации: {settings.llm_model}, энкодер: {settings.embed_model}, k={settings.top_k},",
        f"разбиение: {settings.chunking}, бюджет контекста: {settings.context_budget_chars} симв., лимит агента: {settings.agent_max_tool_calls} вызовов.",
        f"",
        f"## Сводка",
        f"",
        f"| Метрика | Базовый RAG | Агентский RAG |",
        f"|---|---|---|",
        f"| answered | {sb['counts'].get('answered', 0)} | {sa['counts'].get('answered', 0)} |",
        f"| partial | {sb['counts'].get('partial', 0)} | {sa['counts'].get('partial', 0)} |",
        f"| insufficient_context | {sb['counts'].get('insufficient_context', 0)} | {sa['counts'].get('insufficient_context', 0)} |",
        f"| ответы со ссылками | {sb['answers_with_refs']} | {sa['answers_with_refs']} |",
        f"| медианное время, с | {sb['median_elapsed_s']} | {sa['median_elapsed_s']} |",
        f"| ср. число вызовов LLM | {sb['avg_llm_calls']} | {sa['avg_llm_calls']} |",
        f"| вызовы инструментов | — | {json.dumps(sa['tool_calls'], ensure_ascii=False)} |",
        f"",
        f"## Результаты по вопросам",
        f"",
        f"| ID | Тип | Вопрос | Базовый: статус / время | Агент: статус / время / LLM | Инструменты агента |",
        f"|---|---|---|---|---|---|",
    ]
    for q, b, a in zip(questions, baseline, agent):
        lines.append(
            f"| {q['id']} | {q['type']} | {q['question'][:70]} | {b.status} / {b.elapsed_s}с | "
            f"{a.status} / {a.elapsed_s}с / {a.llm_calls} | {_tool_sequence(a)} |"
        )
    lines += [
        f"",
        f"## Разбор случаев (заполняется вручную)",
        f"",
        f"### Случай 1: переход агента между способами поиска",
        f"",
        f"_Указать вопрос, последовательность инструментов из журналов results/journal_*.json и как каждый результат повлиял на следующий выбор._",
        f"",
        f"### Случай 2: агент остановился без полного ответа",
        f"",
        f"_Указать вопрос, причину остановки (limit_reached / model_finished / пустая выдача) и чего не хватило._",
        f"",
    ]
    report = settings.results_dir / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def run_evaluation(settings: Settings, limit: int = 0, modes: str = "both") -> dict:
    questions = load_questions(settings)
    if limit:
        questions = questions[:limit]
    baseline: list[RunRecord] = []
    agent: list[RunRecord] = []
    for q in questions:
        if modes in ("both", "baseline"):
            baseline.append(run_baseline(settings, q["question"]))
        if modes in ("both", "agent"):
            journal = settings.results_dir / f"journal_{q['id']}.json"
            agent.append(run_agent(settings, q["question"], journal_path=journal))
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    if baseline:
        (settings.results_dir / "eval_baseline.json").write_text(
            json.dumps([r.model_dump() for r in baseline], ensure_ascii=False, indent=2), encoding="utf-8")
    if agent:
        (settings.results_dir / "eval_agent.json").write_text(
            json.dumps([r.model_dump() for r in agent], ensure_ascii=False, indent=2), encoding="utf-8")
    report = write_report(settings, questions, baseline, agent)
    return {"baseline": _stats(baseline) if baseline else {}, "agent": _stats(agent) if agent else {}, "report": str(report)}