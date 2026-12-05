# Лабораторная работа № 2. Базовый и агентский RAG

Вариант PostgreSQL 17. Репозиторий содержит собранный Markdown-корпус из 13 источников, два разбиения, Qdrant, SQLite FTS5/BM25, базовый RAG, агент с пятью инструментами и систему сравнения результатов.

## Установка

```bash
python -m pip install -r requirements.txt
cp .env.example .env
```

Токен и адрес генеративной модели задаются через `LLM_API_KEY`, `LLM_BASE_URL` и `LLM_MODEL`. Значение `OBJECT_DESCRIPTIONS=false` позволяет строить индексы без вызовов генеративной LLM.

## Эмбеддеры

### Удалённый

```env
EMBED_BACKEND=remote
EMBED_MODEL=embedder
```

Используется OpenAI-совместимый endpoint `/embeddings` по адресу `LLM_BASE_URL`.

### Локальный на CPU

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-local-embeddings.txt
```

```env
EMBED_BACKEND=local
LOCAL_EMBED_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
LOCAL_EMBED_DEVICE=cpu
EMBED_BATCH_SIZE=16
```

Мультиязычная модель подходит для русских вопросов и английской документации. При первом запуске она скачивается с Hugging Face. Размерность вектора определяется автоматически. Кеш эмбеддингов разделён по backend, модели и устройству, поэтому после смены модели старые векторы не переиспользуются.

## Корпус

В `data/sources.json` перечислены разделы 11.1–11.12 и 14.1. Страница `indexes-types.html` содержит подразделы 11.2.1–11.2.6.

- `data/raw/` — исходные HTML-файлы, создаются командой `download` и не коммитятся.
- `data/download_manifest.json` — URL, дата и размер загрузки.
- `corpus/docs/indexes/` — 12 страниц про индексы.
- `corpus/docs/query-plans/` — Using EXPLAIN.
- `corpus/corpus_manifest.json` — связь Markdown с источниками.

Повторная сборка:

```bash
python -m src.cli download
python -m src.cli ingest
```

`ingest` сохраняет заголовки и их якоря, SQL-блоки, текстовые планы, таблицы и дату скачивания. Навигационные таблицы удаляются.

## Индексация

```bash
python -m src.cli index --scheme both
```

Создаются `index_store/chunks.jsonl`, две Qdrant-коллекции и общий FTS5-индекс для fixed и structural. Для каждого фрагмента сохраняются стабильный ID, путь, абсолютные строки, тип источника, заголовок и URL раздела.

Дополнительные LLM-описания таблиц и кодовых блоков можно включить через `OBJECT_DESCRIPTIONS=true`.

## Проверка разбиения

```bash
python -m src.cli compare-chunking --rationale "Ваше обоснование выбора"
```

Команда сравнивает fixed и structural на первых трёх контрольных вопросах с одинаковым `k` и сохраняет `results/chunking_comparison.json`. Выбранная схема задаётся `CHUNKING` в `.env` и используется обоими режимами.

## Запуск режимов

```bash
python -m src.cli ask "Какой тип индекса PostgreSQL создаётся по умолчанию?"
python -m src.cli agent "Как visibility map влияет на index-only scan?"
```

Базовый режим выполняет один векторный поиск и один вызов генератора. Агент может использовать `search_docs`, `search_fulltext`, `grep_corpus`, `list_dir` и `read_file` с общим лимитом вызовов.

JSON результата содержит:

- `retrieved_ids` — все найденные ID;
- `context_ids` — ID, переданные генератору;
- `sources` — программно подставленные URL, пути и строки;
- `validation`, `error_stage`, `stop_reason`;
- время, число вызовов LLM и инструментов.

## Контрольный прогон и ручная проверка

```bash
python -m src.cli evaluate
```

Команда сохраняет `eval_baseline.json`, `eval_agent.json`, журналы `journal_q*.json`, шаблон `results/manual_review.json` и отчёт. LLM-прогоны в текущем снимке репозитория не выполнялись.

После прогона заполните ручную разметку:

- `grade`: `full`, `partial`, `incorrect` или `unreviewed`;
- `citations_support_all_facts`: подтверждают ли ссылки все факты;
- `correct_insufficient`: корректен ли отказ для вопроса `no_answer`;
- `notes`: пояснение проверки.

Пересборка отчёта без повторных вызовов LLM:

```bash
python -m src.cli report
```

Отчёт включает сводные метрики, сравнение разбиения, покрытие инструментов и два разбора с фрагментами журналов.

## Дополнительные демонстрации

Если агент не использовал какой-либо способ поиска на основных 12 вопросах:

```bash
python -m src.cli evaluate --questions-file demo_questions.json --modes agent --prefix demo
python -m src.cli report --questions-file demo_questions.json --prefix demo
```

В `demo_questions.json` есть BM25, grep, маршрут `list_dir → read_file` и переход от векторного поиска к grep.

## Тесты

```bash
python -m unittest discover -s tests -v
```

Тесты не обращаются к LLM. Проверяются абсолютные строки, стабильность ID, обе FTS-схемы, построение Qdrant с моком эмбеддера, кеш локальных эмбеддингов, ограничения инструментов, grep по подкаталогу, валидная обрезка JSON и отчётность.

## Ограничения

- FTS5 не выполняет стемминг русских слов.
- Бюджет контекста измеряется в символах.
- Qdrant работает локально, сервер не нужен.
- `index_store/` не коммитится и должен быть построен заново после изменения корпуса или эмбеддера.
