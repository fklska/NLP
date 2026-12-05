from __future__ import annotations

import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.llm.agent import run_agent
from src.llm.baseline_rag import run_baseline
from src.db.retrieval import vector_search
from src.utils.config import Settings
from src.utils.schemas import ManualReview, RunRecord


def load_questions(settings: Settings) -> list[dict]:
    return json.loads(settings.questions_file.read_text(encoding="utf-8"))


def _suffix(prefix: str) -> str:
    return f"_{prefix}" if prefix else ""


def _paths(settings: Settings, prefix: str = "") -> dict[str, Path]:
    suffix = _suffix(prefix)
    return {
        "baseline": settings.results_dir / f"eval{suffix}_baseline.json",
        "agent": settings.results_dir / f"eval{suffix}_agent.json",
        "reviews": settings.results_dir / f"manual_review{suffix}.json",
        "report": settings.results_dir / f"report{suffix}.md",
        "chunking": settings.results_dir / "chunking_comparison.json",
    }


def _load_records(path: Path) -> list[RunRecord]:
    if not path.exists():
        return []
    return [RunRecord.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]


def _save_records(path: Path, records: list[RunRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([record.model_dump() for record in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _load_reviews(path: Path) -> dict[tuple[str, str], ManualReview]:
    if not path.exists():
        return {}
    reviews = [ManualReview.model_validate(item) for item in json.loads(path.read_text(encoding="utf-8"))]
    return {(review.question_id, review.mode): review for review in reviews}


def ensure_review_template(path: Path, questions: list[dict], modes: list[str]) -> None:
    reviews = list(_load_reviews(path).values())
    existing = {(review.question_id, review.mode) for review in reviews}
    for question in questions:
        for mode in modes:
            if (question["id"], mode) not in existing:
                reviews.append(ManualReview(question_id=question["id"], mode=mode))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([review.model_dump() for review in reviews], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _stats(
    records: list[RunRecord],
    questions: list[dict],
    reviews: dict[tuple[str, str], ManualReview],
) -> dict:
    statuses = Counter(record.status for record in records)
    elapsed = [record.elapsed_s for record in records]
    tools = Counter()
    grades = Counter()
    supported = 0
    correct_insufficient = 0
    no_answer_ids = {question["id"] for question in questions if question["type"] == "no_answer"}
    for record in records:
        for name, count in record.tool_calls.items():
            tools[name] += count
        review = reviews.get((record.question_id, record.mode))
        grade = review.grade if review else "unreviewed"
        grades[grade] += 1
        if review and review.citations_support_all_facts is True:
            supported += 1
        if record.question_id in no_answer_ids and review and review.correct_insufficient is True:
            correct_insufficient += 1
    return {
        "status_counts": dict(statuses),
        "review_counts": dict(grades),
        "correct_insufficient": correct_insufficient,
        "citations_support_all_facts": supported,
        "median_elapsed_s": round(statistics.median(elapsed), 2) if elapsed else 0,
        "total_llm_calls": sum(record.llm_calls for record in records),
        "avg_llm_calls": round(sum(record.llm_calls for record in records) / len(records), 2) if records else 0,
        "tool_calls": dict(tools),
        "answers_with_refs": sum(bool(record.source_ids) for record in records),
        "total": len(records),
    }


def _tool_counts(record: RunRecord | None) -> str:
    if not record:
        return "—"
    return ", ".join(f"{name}x{count}" for name, count in record.tool_calls.items()) or "—"


def _md(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _review_value(reviews: dict, record: RunRecord | None, field: str) -> str:
    if not record:
        return "—"
    review = reviews.get((record.question_id, record.mode))
    if not review:
        return "unreviewed"
    value = getattr(review, field)
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "да" if value else "нет"
    return str(value)


def _chunking_section(settings: Settings, path: Path) -> list[str]:
    lines = ["## Сравнение разбиения", ""]
    if not path.exists():
        return lines + ["Сравнение ещё не запущено.", ""]
    data = json.loads(path.read_text(encoding="utf-8"))
    lines.extend([
        f"k={data['k']}; выбрано: `{data['selected_scheme']}`.",
        "",
        "| Вопрос | Fixed: ID | Structural: ID |",
        "|---|---|---|",
    ])
    for item in data["questions"]:
        fixed = ", ".join(chunk["id"] for chunk in item["fixed"])
        structural = ", ".join(chunk["id"] for chunk in item["structural"])
        lines.append(f"| {_md(item['question'])} | {fixed or '—'} | {structural or '—'} |")
    lines.extend(["", f"Обоснование: {data.get('rationale') or 'не заполнено'}.", ""])
    return lines


def _case_lines(settings: Settings, prefix: str, title: str, record: RunRecord | None) -> list[str]:
    lines = [f"### {title}", ""]
    if not record:
        return lines + ["Подходящий случай появится после прогона агента.", ""]
    lines.extend([
        f"Вопрос: {record.question}",
        "",
        f"Статус: `{record.status}`; остановка: `{record.stop_reason}`.",
        "",
    ])
    if record.missing_info:
        lines.extend([f"Недостающие сведения: {record.missing_info}", ""])
    journal_path = settings.results_dir / f"journal{_suffix(prefix)}_{record.question_id}.json"
    if not journal_path.exists():
        return lines + [f"Журнал не найден: {journal_path.name}.", ""]
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    for step in journal.get("steps", []):
        locations = json.dumps(step.get("locations", []), ensure_ascii=False)
        ids = ", ".join(step.get("result_ids", [])) or "—"
        lines.append(
            f"{step['step']}. `{step['tool']}` с аргументами `{json.dumps(step['args'], ensure_ascii=False)}`. "
            f"ID: {ids}; позиции: `{locations}`; следующий шаг: `{step.get('next_tool', 'finish')}`."
        )
        if step.get("assistant_note"):
            lines.append(f"   Примечание модели: {step['assistant_note']}")
        if step.get("error"):
            lines.append(f"   Ошибка: {step['error']}")
    lines.append("")
    return lines


def _has_navigation_route(records: list[tuple[str, RunRecord]], settings: Settings) -> bool:
    for prefix, record in records:
        path = settings.results_dir / f"journal{_suffix(prefix)}_{record.question_id}.json"
        if not path.exists():
            continue
        steps = json.loads(path.read_text(encoding="utf-8")).get("steps", [])
        tools = [step.get("tool") for step in steps]
        for index, tool in enumerate(tools):
            if tool == "list_dir" and "read_file" in tools[index + 1:]:
                return True
    return False


def write_report(
    settings: Settings,
    questions: list[dict],
    baseline: list[RunRecord],
    agent: list[RunRecord],
    prefix: str = "",
) -> Path:
    paths = _paths(settings, prefix)
    paths["report"].parent.mkdir(parents=True, exist_ok=True)
    reviews = _load_reviews(paths["reviews"])
    baseline_stats = _stats(baseline, questions, reviews)
    agent_stats = _stats(agent, questions, reviews)
    baseline_by_id = {record.question_id: record for record in baseline}
    agent_by_id = {record.question_id: record for record in agent}
    encoder = settings.local_embed_model if settings.embed_backend == "local" else settings.embed_model
    lines = [
        "# Сравнение базового RAG и агентского RAG",
        "",
        f"Сгенерировано: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        f"Генератор: `{settings.llm_model}`; энкодер: `{encoder}`; backend: `{settings.embed_backend}`.",
        "",
        f"k={settings.top_k}; разбиение: `{settings.chunking}`; бюджет контекста: {settings.context_budget_chars} символов; лимит агента: {settings.agent_max_tool_calls} вызовов.",
        "",
        "## Сводка",
        "",
        "Оценки full/partial/incorrect и подтверждение фактов заполняются вручную в файле manual_review.",
        "",
        "| Метрика | Базовый RAG | Агентский RAG |",
        "|---|---|---|",
    ]
    metrics = [
        ("answered", lambda stats: stats["status_counts"].get("answered", 0)),
        ("partial по статусу модели", lambda stats: stats["status_counts"].get("partial", 0)),
        ("insufficient_context", lambda stats: stats["status_counts"].get("insufficient_context", 0)),
        ("полные по ручной проверке", lambda stats: stats["review_counts"].get("full", 0)),
        ("частичные по ручной проверке", lambda stats: stats["review_counts"].get("partial", 0)),
        ("неверные по ручной проверке", lambda stats: stats["review_counts"].get("incorrect", 0)),
        ("без ручной проверки", lambda stats: stats["review_counts"].get("unreviewed", 0)),
        ("корректный отказ для no_answer", lambda stats: stats["correct_insufficient"]),
        ("ссылки подтверждают все факты", lambda stats: stats["citations_support_all_facts"]),
        ("ответы со ссылками", lambda stats: stats["answers_with_refs"]),
        ("медианное время, с", lambda stats: stats["median_elapsed_s"]),
        ("всего вызовов LLM", lambda stats: stats["total_llm_calls"]),
    ]
    for title, getter in metrics:
        lines.append(f"| {title} | {getter(baseline_stats)} | {getter(agent_stats)} |")
    lines.extend([
        f"| вызовы инструментов | — | {_md(json.dumps(agent_stats['tool_calls'], ensure_ascii=False))} |",
        "",
        "## Результаты по вопросам",
        "",
        "| ID | Тип | Базовый: статус / оценка | Агент: статус / оценка | Время B/A, с | LLM B/A | Инструменты агента |",
        "|---|---|---|---|---|---|---|",
    ])
    for question in questions:
        base = baseline_by_id.get(question["id"])
        agent_record = agent_by_id.get(question["id"])
        base_status = f"{base.status} / {_review_value(reviews, base, 'grade')}" if base else "—"
        agent_status = f"{agent_record.status} / {_review_value(reviews, agent_record, 'grade')}" if agent_record else "—"
        elapsed = f"{base.elapsed_s if base else '—'} / {agent_record.elapsed_s if agent_record else '—'}"
        llm_calls = f"{base.llm_calls if base else '—'} / {agent_record.llm_calls if agent_record else '—'}"
        lines.append(
            f"| {question['id']} | {question['type']} | {base_status} | {agent_status} | {elapsed} | {llm_calls} | {_tool_counts(agent_record)} |"
        )
    coverage_records = [("", record) for record in agent]
    if prefix != "demo":
        demo_records = _load_records(_paths(settings, "demo")["agent"])
        coverage_records.extend(("demo", record) for record in demo_records)
    used_tools = set().union(*(set(record.tool_calls) for _, record in coverage_records)) if coverage_records else set()
    all_tools = {"search_docs", "search_fulltext", "grep_corpus", "list_dir", "read_file"}
    missing = sorted(all_tools - used_tools)
    lines.extend(["", "## Покрытие способов поиска", ""])
    if not coverage_records:
        lines.append("Агентский прогон ещё не выполнен.")
    elif missing:
        lines.append("Не использованы: " + ", ".join(f"`{name}`" for name in missing) + ". Запустите подходящие вопросы из `demo_questions.json`.")
    elif not _has_navigation_route(coverage_records, settings):
        lines.append("Все инструменты использованы, но маршрут `list_dir` → `read_file` не показан. Запустите `demo_list_read`.")
    else:
        lines.append("В основных или демонстрационных журналах использованы все инструменты и показан маршрут `list_dir` → `read_file`.")
    lines.append("")
    lines.extend(_chunking_section(settings, paths["chunking"]))
    lines.extend(["## Разбор случаев", ""])
    transition_pair = next(((p, record) for p, record in coverage_records if len(record.tool_calls) > 1), ("", None))
    transition_prefix, transition = transition_pair
    lines.extend(_case_lines(settings, transition_prefix, "Случай 1: переход между способами поиска", transition))
    stopped_pair = next((
        (p, record) for p, record in coverage_records
        if (record.status != "answered" or record.stop_reason == "limit_reached")
        and (not transition or p != transition_prefix or record.question_id != transition.question_id)
    ), ("", None))
    if not stopped_pair[1]:
        stopped_pair = next(((p, record) for p, record in coverage_records if len(record.tool_calls) <= 1), ("", None))
    stopped_prefix, stopped = stopped_pair
    lines.extend(_case_lines(settings, stopped_prefix, "Случай 2: один способ поиска или остановка без полного ответа", stopped))
    paths["report"].write_text("\n".join(lines), encoding="utf-8")
    return paths["report"]


def run_chunking_comparison(settings: Settings, k: int | None = None, rationale: str = "") -> dict:
    k = k or settings.top_k
    questions = load_questions(settings)[:3]
    results = []
    for question in questions:
        item = {"id": question["id"], "question": question["question"]}
        for scheme in ("fixed", "structural"):
            chunks = vector_search(settings, question["question"], k=k, scheme=scheme)
            item[scheme] = [
                {
                    "id": chunk.id,
                    "rel_path": chunk.rel_path,
                    "line_start": chunk.line_start,
                    "line_end": chunk.line_end,
                    "url": chunk.url,
                    "score": round(chunk.score, 4),
                    "preview": chunk.text[:500],
                }
                for chunk in chunks
            ]
        results.append(item)
    path = _paths(settings)["chunking"]
    previous = {}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
    payload = {
        "k": k,
        "selected_scheme": settings.chunking,
        "rationale": rationale or previous.get("rationale", ""),
        "questions": results,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def run_evaluation(settings: Settings, limit: int = 0, modes: str = "both", prefix: str = "") -> dict:
    if modes not in ("both", "baseline", "agent"):
        raise ValueError("modes должен быть both, baseline или agent")
    questions = load_questions(settings)
    if limit:
        questions = questions[:limit]
    paths = _paths(settings, prefix)
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    baseline: list[RunRecord] = []
    agent: list[RunRecord] = []
    for question in questions:
        if modes in ("both", "baseline"):
            baseline.append(run_baseline(settings, question["question"], question_id=question["id"]))
        if modes in ("both", "agent"):
            journal = settings.results_dir / f"journal{_suffix(prefix)}_{question['id']}.json"
            agent.append(run_agent(settings, question["question"], journal_path=journal, question_id=question["id"]))
    selected_modes = []
    report_baseline = baseline
    report_agent = agent
    if modes in ("both", "baseline"):
        _save_records(paths["baseline"], baseline)
        selected_modes.append("baseline")
    else:
        report_baseline = _load_records(paths["baseline"])
    if modes in ("both", "agent"):
        _save_records(paths["agent"], agent)
        selected_modes.append("agent")
    else:
        report_agent = _load_records(paths["agent"])
    review_modes = list(selected_modes)
    if report_baseline and "baseline" not in review_modes:
        review_modes.append("baseline")
    if report_agent and "agent" not in review_modes:
        review_modes.append("agent")
    ensure_review_template(paths["reviews"], questions, review_modes)
    report = write_report(settings, questions, report_baseline, report_agent, prefix)
    reviews = _load_reviews(paths["reviews"])
    return {
        "baseline": _stats(baseline, questions, reviews) if selected_modes.count("baseline") else {},
        "agent": _stats(agent, questions, reviews) if selected_modes.count("agent") else {},
        "reviews": str(paths["reviews"]),
        "report": str(report),
    }


def build_report_from_saved(settings: Settings, prefix: str = "") -> Path:
    questions = load_questions(settings)
    paths = _paths(settings, prefix)
    baseline = _load_records(paths["baseline"])
    agent = _load_records(paths["agent"])
    modes = []
    if baseline or paths["baseline"].exists():
        modes.append("baseline")
    if agent or paths["agent"].exists():
        modes.append("agent")
    if not modes:
        modes = ["baseline", "agent"]
    ensure_review_template(paths["reviews"], questions, modes)
    return write_report(settings, questions, baseline, agent, prefix)
