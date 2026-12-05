# NLP — лаб2: базовый и агентский RAG (PostgreSQL 17)

## Структура

- `src/cli.py` — точка входа typer: ingest | index | compare-chunking | ask | agent | evaluate.
- `src/utils/` — `config.py` (pydantic-settings, `.env` — модели, base_url, k, бюджеты,
  пути; токен `LLM_API_KEY` из окружения), `schemas.py` (`Chunk` с полем `embed_text`,
  `RetrievedChunk`, `Answer` + валидатор ID, `RunRecord`), `ingest.py` (HTML/MD -> Markdown-дерево
  `corpus/` + манифест), `chunking.py` (fixed + structural; объектный анализ: таблицы/формулы/
  изображения/код вырезаются и заменяются LLM-описаниями в `embed_text`), `evaluate.py`
  (прогон обоих режимов, `results/report.md`).
- `src/llm/` — `chat.py` (`ChatOpenAI`, temp=0, reasoning_effort), `embeddings.py`
  (батчи по 16 + кеш `.f32`), `objdesc.py` (LLM-описания объектов, кеш `obj_desc_cache/`),
  `baseline_rag.py` (top-k -> контекст -> 1 вызов LLM, json_schema-схема `Answer`),
  `agent_tools.py` (search_docs, search_fulltext, grep_corpus, list_dir, read_file;
  песочница в corpus/, лимиты выдачи), `agent.py` (bind_tools-цикл, лимит вызовов, дедуп, журнал).
- `src/db/` — `chunk_store.py` (`chunks.jsonl` + обратное отображение путь/строки -> ID),
  `vector_index.py` (Qdrant local, `chunks_fixed`/`chunks_structural`), `fts_index.py`
  (SQLite FTS5 + BM25), `retrieval.py` (единая `vector_search`).
- `sample/raw/` — фиктивный мини-корпус для smoke-теста; `questions.json` — 12 вопросов.

## Команды

```bash
python -m src.cli ingest [--raw-dir data/raw] [--corpus-dir ...]
python -m src.cli index [--corpus-dir ...] [--index-dir ...] [--scheme both|fixed|structural]
python -m src.cli compare-chunking
python -m src.cli ask "вопрос"
python -m src.cli agent "вопрос"
python -m src.cli evaluate [--limit N] [--modes both|baseline|agent]
```

Запуск из корня проекта; для smoke-теста добавлять `--corpus-dir sample_corpus
--index-dir sample_index`.

## Ключевые решения

- Модели: `qwen4` (генерация, tool-calling и `json_schema` structured output
  проверены) и `embedder` (2560d) через LiteLLM-прокси; всё настраивается в `.env`.
- Эмбеддинги кешуются на диске (`index_store/embed_cache/`), батчами по 16.
- Валидация ответа: ID источников должны входить в переданный контекст;
  при answered/partial требуется >=1 ссылка (проверяется Pydantic-валидатором).
- FTS5 без стемминга (ограничение русской морфологии) — зафиксировано в README.
- Реальные данные корпуса ещё не загружены: `data/raw/` пуст, слаги страниц
  11.8–11.12 в `data/sources.json` помечены status=todo.

## Зависимости

Системный Python 3.12, всё уже установлено (см. `requirements.txt`).