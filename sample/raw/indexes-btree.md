# 11.2. B-Tree

B-Tree — это тип индекса по умолчанию в PostgreSQL. Команда `CREATE INDEX` без
явного указания `USING` создаёт именно B-tree индекс.

## 11.2.3. Упорядочивание

B-tree хранит ключи в отсортированном порядке. Поэтому индекс может быть
использован для выполнения `ORDER BY` без отдельного узла сортировки в плане
запроса, особенно при ограничении числа строк через `LIMIT`.

```sql
CREATE INDEX films_release_idx ON films (release_year);
EXPLAIN SELECT * FROM films ORDER BY release_year LIMIT 10;
```

```text
                             QUERY PLAN
---------------------------------------------------------------------
 Limit  (cost=0.42..8.44 rows=10 width=36)
   ->  Index Scan using films_release_idx on films
```

## 11.2.4. Многоколоночные индексы

Индекс можно создать по нескольким столбцам; он используется для запросов,
фильтрующих по ведущим столбцам.

```sql
CREATE INDEX actors_name_idx ON films (last_name, first_name);
```