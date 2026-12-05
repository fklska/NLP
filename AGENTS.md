# NLP — лабораторная № 2

## Назначение

Базовый и агентский RAG по PostgreSQL 17. Корпус: 12 страниц разделов 11.1–11.12 и страница 14.1 Using EXPLAIN.

## Структура

- `data/sources.json` — проверенный манифест 13 URL.
- `data/raw/` — исходные HTML; `data/download_manifest.json` — даты загрузки.
- `corpus/` — UTF-8 Markdown и общий манифест.
- `questions.json` — 12 контрольных вопросов с фактами, путями и URL.
- `demo_questions.json` — отдельные демонстрации инструментов.
- `src/utils/download.py` — скачивание; `ingest.py` — HTML/Markdown → корпус.
- `src/utils/chunking.py` — fixed и structural, абсолютные строки и section URL.
- `src/llm/embeddings.py` — удалённый или локальный CPU backend, кеш по модели.
- `src/db/` — Qdrant, FTS5/BM25, общий поиск и обратное отображение.
- `src/llm/baseline_rag.py` — один поиск, один LLM-вызов, проверка ID и источники.
- `src/llm/agent.py` — цикл агента, дедупликация доказательств и журналы.
- `src/llm/agent_tools.py` — пять инструментов с sandbox и лимитами.
- `src/utils/evaluate.py` — прогоны, ручная разметка, сравнение и отчёты.
- `tests/` — unittest без обращений к LLM.

## Команды

```bash
python -m src.cli download
python -m src.cli ingest
python -m src.cli index --scheme both
python -m src.cli compare-chunking
python -m src.cli ask "вопрос"
python -m src.cli agent "вопрос"
python -m src.cli evaluate
python -m src.cli report
python -m unittest discover -s tests -v
```

## Конфигурация

Скопировать `.env.example` в `.env`. Для удалённых эмбеддингов: `EMBED_BACKEND=remote`. Для MiniLM на CPU: `EMBED_BACKEND=local`, зависимости находятся в `requirements-local-embeddings.txt`.

`OBJECT_DESCRIPTIONS=false` отключает вызовы генеративной LLM при индексации. `CHUNKING`, `TOP_K`, бюджет контекста и лимиты инструментов общие для сравнения режимов.

## Результаты

`index_store/` генерируется и игнорируется Git. Сырые источники и корпус хранятся в репозитории. Результаты прогонов, ручная разметка и отчёты находятся в `results/`. В текущем снимке LLM/RAG-прогоны не выполнялись.
