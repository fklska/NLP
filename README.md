# Лабораторная работа № 2. Базовый и агентский RAG (вариант PostgreSQL 17)

Каркас приложения: корпус документации PostgreSQL 17, два разбиения, векторный
(Qdrant local) и полнотекстовый (SQLite FTS5 + BM25) индексы, базовый RAG и
агентский RAG с четырьмя способами поиска, контрольный набор из 12 вопросов
и сравнительный отчёт.

## Стек и модели

- Генерация: `qwen4` через OpenAI-совместимый прокси LiteLLM (`LLM_BASE_URL`).
- Энкодер (ru/en, 2560d): `embedder` того же прокси.
- Библиотеки: langchain-core, langchain-openai, pydantic-settings, typer,
  qdrant-client (local mode), beautifulsoup4/lxml, requests. Версии — в
  `requirements.txt` (все уже установлены системным Python 3.12).
- Ключ/токен читается из переменной окружения `LLM_API_KEY` (или `.env`).

Все настройки моделей и параметров — через файл `.env` (см. `.env.example`):
модели, base_url, k, бюджет контекста, лимиты агента, пути. Скопируйте
`.env.example` в `.env` и поправьте под себя.

## Структура

```
data/sources.json     манифест URL (черновик: слаги 11.8–11.12 уточнить)
data/raw/             сюда складываются скачанные страницы (.html или .md)
sample/raw/           фиктивный мини-корпус для smoke-теста
corpus/               [генерируется] docs/indexes/, docs/query-plans/, corpus_manifest.json
index_store/          [генерируется] chunks.jsonl, qdrant/, fts.sqlite, embed_cache/, obj_desc_cache/
results/              [генерируется] прогоны, журналы агента, report.md
questions.json        12 контрольных вопросов (3×4 типа) с ожидаемыми фактами
src/
  cli.py              точка входа (typer)
  utils/              config, schemas, ingest, chunking, evaluate
  llm/                chat (ChatOpenAI), embeddings, objdesc (описания объектов
                      через LLM), baseline_rag, agent, agent_tools
  db/                 chunk_store, vector_index (qdrant), fts_index (FTS5), retrieval
```

### Объектный чанкинг

При индексации из каждого фрагмента вырезаются таблицы, формулы (`$$…$$`),
изображения (`![…](…)`) и кодовые блоки; для каждого объекта LLM пишет
короткое описание (кеш `index_store/obj_desc_cache/`), описания подставляются
вместо объектов в `embed_text` — он эмбедится и используется для векторного
поиска. Исходный `text` остаётся сырым и попадает в контекст ответа.
Включение: `OBJECT_DESCRIPTIONS` в `.env`.

## Команды

```bash
python -m src.cli ingest [--raw-dir data/raw]        # raw -> corpus + манифест
python -m src.cli index [--corpus-dir corpus]         # чанки, qdrant x2, FTS5
python -m src.cli compare-chunking                     # 3 вопроса, fixed vs structural
python -m src.cli ask "вопрос"                          # базовый RAG
python -m src.cli agent "вопрос"                        # агентский RAG + журнал
python -m src.cli evaluate [--limit N] [--modes both|baseline|agent]
```

Для smoke-теста без реальных данных:

```bash
python -m src.cli ingest --raw-dir sample/raw --corpus-dir sample_corpus
python -m src.cli index --corpus-dir sample_corpus --index-dir sample_index
python -m src.cli ask "Какой тип индекса по умолчанию?" --corpus-dir sample_corpus --index-dir sample_index
```

## Пайплайн с реальными данными

1. Скачайте 13 страниц (11.1–11.12 + 14.1) в `data/raw/` с префиксом URL
   `/docs/17/`; сверьте слаги с `data/sources.json`.
2. `ingest` конвертирует HTML в UTF-8 Markdown (заголовки, SQL-блоки, таблицы),
   раскладывает по `corpus/docs/indexes/` и `corpus/docs/query-plans/`,
   пишет `corpus_manifest.json` (URL, дата загрузки).
3. `index` строит два разбиения (fixed: размер+overlap; structural: границы
   разделов), эмбеддинги с дисковым кешем, две qdrant-коллекции, FTS5+BM25,
   `chunks.jsonl` и обратное отображение (путь+строки -> ID чанков).
4. `compare-chunking` — сравнение выдачи при одинаковом k на 3 пробных
   вопросах; выбор разбиения обоснуйте в отчёте.
5. `evaluate` прогоняет оба режима на 12 вопросах и пишет `results/report.md`.

## Ограничения

- FTS5 без стемминга: русская морфология матчится только по точным словам
  (английские термины B-tree, EXPLAIN ищутся корректно).
- qdrant-client работает в local mode (файлы), сервер не нужен.
- Контрольные вопросы и ожидаемые источники в `questions.json` уточняются
  после появления реального корпуса.