# Сравнение базового RAG и агентского RAG

Сгенерировано: 2026-12-06T14:36:35+03:00

Генератор: `qwen3.8-27b`; энкодер: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`; backend: `local`.

k=6; разбиение: `structural`; бюджет контекста: 6000 символов; лимит агента: 8 вызовов.

## Сводка

Оценки full/partial/incorrect и подтверждение фактов заполняются вручную в файле manual_review.

| Метрика | Базовый RAG | Агентский RAG |
|---|---|---|
| answered | 0 | 0 |
| partial по статусу модели | 5 | 9 |
| insufficient_context | 7 | 3 |
| полные по ручной проверке | 5 | 8 |
| частичные по ручной проверке | 2 | 4 |
| неверные по ручной проверке | 5 | 0 |
| без ручной проверки | 0 | 0 |
| корректный отказ для no_answer | 3 | 3 |
| ссылки подтверждают все факты | 4 | 6 |
| ответы со ссылками | 6 | 9 |
| медианное время, с | 6.81 | 26.61 |
| всего вызовов LLM | 12 | 64 |
| вызовы инструментов | — | {"search_docs": 13, "search_fulltext": 15, "grep_corpus": 8, "read_file": 20, "list_dir": 5} |

## Результаты по вопросам

| ID | Тип | Базовый: статус / оценка | Агент: статус / оценка | Время B/A, с | LLM B/A | Инструменты агента |
|---|---|---|---|---|---|---|
| q01 | direct | insufficient_context / incorrect | partial / partial | 4.36 / 27.08 | 1 / 8 | search_docsx1, search_fulltextx1, grep_corpusx3, read_filex1 |
| q02 | direct | insufficient_context / incorrect | partial / full | 4.49 / 24.18 | 1 / 8 | search_docsx1, search_fulltextx3, read_filex1, grep_corpusx2 |
| q03 | direct | partial / full | partial / full | 7.45 / 14.76 | 1 / 5 | search_docsx1, search_fulltextx2, read_filex1 |
| q04 | paraphrased | partial / partial | partial / full | 11.14 / 26.85 | 1 / 5 | search_docsx1, search_fulltextx1, read_filex2 |
| q05 | paraphrased | insufficient_context / incorrect | partial / full | 5.67 / 19.96 | 1 / 4 | search_docsx1, search_fulltextx1, read_filex1 |
| q06 | paraphrased | partial / incorrect | partial / partial | 12.72 / 38.71 | 1 / 7 | search_docsx1, search_fulltextx1, grep_corpusx1, list_dirx1, read_filex3 |
| q07 | multi_source | partial / full | partial / full | 14.91 / 38.34 | 1 / 5 | search_docsx1, search_fulltextx1, read_filex3 |
| q08 | multi_source | insufficient_context / incorrect | partial / partial | 4.43 / 36.4 | 1 / 5 | search_docsx1, search_fulltextx1, read_filex4 |
| q09 | multi_source | partial / partial | partial / partial | 15.77 / 37.23 | 1 / 5 | search_docsx1, search_fulltextx1, read_filex4 |
| q10 | no_answer | insufficient_context / full | insufficient_context / full | 6.86 / 8.56 | 1 / 1 | — |
| q11 | no_answer | insufficient_context / full | insufficient_context / full | 6.76 / 26.37 | 1 / 6 | search_docsx2, search_fulltextx2, list_dirx3, grep_corpusx1 |
| q12 | no_answer | insufficient_context / full | insufficient_context / full | 6.43 / 24.35 | 1 / 5 | search_docsx2, search_fulltextx1, grep_corpusx1, list_dirx1 |

## Покрытие способов поиска

В основных или демонстрационных журналах использованы все инструменты и показан маршрут `list_dir` → `read_file`.

## Сравнение разбиения

k=6; выбрано: `structural`.

| Вопрос | Fixed: ID | Structural: ID |
|---|---|---|
| Какой тип индекса PostgreSQL создаёт по умолчанию, если не указан USING? | 2c264ca5f0056481, f210ea915ffbc53e, 71d22053a86cd611, 739fdf9ab9d9c882, c1b4307c161acfbf, 0fa0a1e59de16474 | 3c982391a8b2cb76, f83abcfd0b83708f, a62e11d28689a7d9, 436bd60e8049e10a, aac1c5e6815a8494, 97e253759df11561 |
| Для каких данных предназначен GIN-индекс и какие условия он умеет ускорять? | d621cb4f83286242, 8618e3e0fe100e37, 5231d1bce1a4dd09, 527e17e966bf5c14, 095e99e279a12e99, 3fb065affd763d77 | 0ad7248e3afa34f5, 4993c96f371ba203, eb452f1cedabc2a5, 8e2a225469aa70d3, 987db2adf96e57a4, f20005b9096e4648 |
| Что такое BRIN-индекс и для каких данных он подходит? | e7c05de26780b07c, 7d51055980dd5169, 0016f51c9c7438f4, f93222ad0f38a0e2, 31d41c7aacd598e4, 64cf4e6d96bbc146 | da279e42bcfd8918, b2c531da85ecf9c1, 0ad7248e3afa34f5, 0cf9a9e6613f4ab5, 3c982391a8b2cb76, 436bd60e8049e10a |

Обоснование: structural выбрано: фрагменты следуют заголовкам секций документации (абсолютные строки + URL секции с якорем), что даёт семантически цельный контекст и корректные источники; fixed режет по символам и рвёт секции пополам. На 3 тестовых вопроса structural находит нужные секции целиком..

## Разбор случаев

### Случай 1: переход между способами поиска

Вопрос: Какой тип индекса PostgreSQL создаёт по умолчанию, если не указан USING?

Статус: `partial`; остановка: `model_finished`.

Недостающие сведения: Прямое указание в документации: «Если USING не указан, по умолчанию создаётся B-tree индекс». В предоставленных фрагментах такого явного утверждения нет.

1. `search_docs` с аргументами `{"query": "default index type when USING is not specified CREATE INDEX"}`. ID: 307b9d6648687d23, 6a7fec3164930a6f, 56274d2428d5616d, d177a91b0dfb5d10, 88e4cdd7f0f84512, ad4b12a618849520; позиции: `[]`; следующий шаг: `search_fulltext`.
   Примечание модели: Проверю в документации, какой тип индекса используется по умолчанию при создании индекса без указания `USING`.
2. `search_fulltext` с аргументами `{"query": "CREATE INDEX default btree USING index method"}`. ID: ad4b12a618849520, d177a91b0dfb5d10, e3bbe354feccc2b7, fc6054f964fe3400, 66234594b3b58823, a76584d772b485a9; позиции: `[]`; следующий шаг: `grep_corpus`.
   Примечание модели: Результат не дал прямого ответа. Поищу в справочнике по синтаксису `CREATE INDEX`.
3. `grep_corpus` с аргументами `{"pattern": "default.*btree|btree.*default|default index method", "regex": true}`. ID: —; позиции: `[]`; следующий шаг: `grep_corpus`.
   Примечание модели: Посмотрю справочную страницу `CREATE INDEX`, где описан синтаксис и значение по умолчанию.
4. `grep_corpus` с аргументами `{"pattern": "USING", "path": "docs/sql"}`. ID: —; позиции: `[]`; следующий шаг: `grep_corpus`.
   Примечание модели: Попробую найти справочную страницу `CREATE INDEX` и прочитать её.
   Ошибка: путь не найден или вне корпуса
5. `grep_corpus` с аргументами `{"pattern": "CREATE INDEX", "regex": false}`. ID: 66234594b3b58823, 79b169b6581a3b3b, a19cda5ee6a837d6, 746c770ab3febe35, 38d2e63e37cd1d11, fc6054f964fe3400, 3548c6a494d861fb, a76584d772b485a9, f60ae65f5d37a14f, d177a91b0dfb5d10, 6b7064275fdf8c19, 2ee00849d0277953, 873900759fae1c3f, 17113ad7320f25aa, 6a7fec3164930a6f, a867c033b2ad4328, 144be2eafd8a1d36, ad4b12a618849520; позиции: `[{"rel_path": "docs/indexes/indexes-collations.md", "line_start": 16, "line_end": 16}, {"rel_path": "docs/indexes/indexes-collations.md", "line_start": 37, "line_end": 37}, {"rel_path": "docs/indexes/indexes-expressional.md", "line_start": 18, "line_end": 18}, {"rel_path": "docs/indexes/indexes-expressional.md", "line_start": 34, "line_end": 34}, {"rel_path": "docs/indexes/indexes-expressional.md", "line_start": 37, "line_end": 37}, {"rel_path": "docs/indexes/indexes-index-only-scans.md", "line_start": 27, "line_end": 27}, {"rel_path": "docs/indexes/indexes-index-only-scans.md", "line_start": 47, "line_end": 47}, {"rel_path": "docs/indexes/indexes-index-only-scans.md", "line_start": 65, "line_end": 65}, {"rel_path": "docs/indexes/indexes-intro.md", "line_start": 30, "line_end": 30}, {"rel_path": "docs/indexes/indexes-multicolumn.md", "line_start": 27, "line_end": 27}, {"rel_path": "docs/indexes/indexes-opclass.md", "line_start": 9, "line_end": 9}, {"rel_path": "docs/indexes/indexes-opclass.md", "line_start": 16, "line_end": 16}, {"rel_path": "docs/indexes/indexes-ordering.md", "line_start": 15, "line_end": 15}, {"rel_path": "docs/indexes/indexes-ordering.md", "line_start": 16, "line_end": 16}, {"rel_path": "docs/indexes/indexes-partial.md", "line_start": 28, "line_end": 28}, {"rel_path": "docs/indexes/indexes-partial.md", "line_start": 61, "line_end": 61}, {"rel_path": "docs/indexes/indexes-partial.md", "line_start": 123, "line_end": 123}, {"rel_path": "docs/indexes/indexes-partial.md", "line_start": 124, "line_end": 124}, {"rel_path": "docs/indexes/indexes-partial.md", "line_start": 125, "line_end": 125}, {"rel_path": "docs/indexes/indexes-partial.md", "line_start": 127, "line_end": 127}, {"rel_path": "docs/indexes/indexes-partial.md", "line_start": 134, "line_end": 134}, {"rel_path": "docs/indexes/indexes-types.md", "line_start": 11, "line_end": 11}, {"rel_path": "docs/indexes/indexes-types.md", "line_start": 15, "line_end": 15}]`; следующий шаг: `read_file`.
   Примечание модели: Найду справочную страницу `CREATE INDEX` в корпусе.
6. `read_file` с аргументами `{"path": "docs/indexes/indexes-types.md", "start_line": 1, "end_line": 40}`. ID: f83abcfd0b83708f, ad4b12a618849520, e3bbe354feccc2b7, 9dfdbc94f9e37db2; позиции: `[{"rel_path": "docs/indexes/indexes-types.md", "line_start": 1, "line_end": 40}]`; следующий шаг: `finish`.
   Примечание модели: Прочитаю раздел о типах индексов, где обычно упоминается значение по умолчанию.

### Случай 2: один способ поиска или остановка без полного ответа

Вопрос: Для каких данных предназначен GIN-индекс и какие условия он умеет ускорять?

Статус: `partial`; остановка: `model_finished`.

Недостающие сведения: В предоставленных фрагментах нет подробного описания семантики каждого оператора (<@, @>, =, &&) — на них дана ссылка на раздел 9.19, который не включён. Также нет перечня всех GIN-операторных классов из Table 64.3 и списка доступных в contrib.

1. `search_docs` с аргументами `{"query": "GIN index types of data conditions it accelerates"}`. ID: 8e2a225469aa70d3, 0ad7248e3afa34f5, d59a9962bd450e3b, e295cdd540977ea5, da279e42bcfd8918, a867c033b2ad4328; позиции: `[]`; следующий шаг: `search_fulltext`.
2. `search_fulltext` с аргументами `{"query": "GIN index supported data types"}`. ID: 8e2a225469aa70d3, ad4b12a618849520, da279e42bcfd8918, d59a9962bd450e3b, 38d2e63e37cd1d11, 6b7064275fdf8c19; позиции: `[]`; следующий шаг: `read_file`.
3. `read_file` с аргументами `{"path": "docs/indexes/indexes-types.md", "start_line": 75, "end_line": 110}`. ID: 8e2a225469aa70d3, da279e42bcfd8918; позиции: `[{"rel_path": "docs/indexes/indexes-types.md", "line_start": 75, "line_end": 97}]`; следующий шаг: `search_fulltext`.
   Примечание модели: Нашёл раздел о GIN. Прочитаю полный текст, чтобы получить все поддерживаемые типы данных и условия.
4. `search_fulltext` с аргументами `{"query": "GIN operator classes table 64.3 jsonb hstore tsvector"}`. ID: 8e2a225469aa70d3, b2c531da85ecf9c1, da279e42bcfd8918, 23fa3ccfbbdef0e8, d177a91b0dfb5d10, 689b518d0ebc09ed; позиции: `[]`; следующий шаг: `grep_corpus`.
   Примечание модели: Теперь посмотрю таблицу 64.3 со стандартными GIN-операторными классами, чтобы перечислить поддерживаемые типы данных.
5. `grep_corpus` с аргументами `{"pattern": "64.3", "regex": false}`. ID: b2c531da85ecf9c1, 8e2a225469aa70d3; позиции: `[{"rel_path": "docs/indexes/indexes-types.md", "line_start": 71, "line_end": 71}, {"rel_path": "docs/indexes/indexes-types.md", "line_start": 86, "line_end": 86}]`; следующий шаг: `grep_corpus`.
   Примечание модели: Найду таблицу 64.3 со стандартными GIN-операторными классами.
6. `grep_corpus` с аргументами `{"pattern": "GIN Operator Classes", "regex": false}`. ID: —; позиции: `[]`; следующий шаг: `search_fulltext`.
   Примечание модели: Таблица 64.3 находится в главе 64. Найду её.
7. `search_fulltext` с аргументами `{"query": "GIN operator class array jsonb hstore tsvector gist", "k": 8}`. ID: 8e2a225469aa70d3, 23fa3ccfbbdef0e8, ad4b12a618849520, da279e42bcfd8918, d59a9962bd450e3b, b2c531da85ecf9c1; позиции: `[]`; следующий шаг: `finish`.
