# Линия D: родитель по правилу — офлайн-часть (шаг 5 плана закрытия)

Исполнитель — Codex, worktree `~/projects/ai/regulatory-rag-parent-rule`, ветка
`feat/parent-rule`, база `31e8a05` (= `feat/unified-eval` `6adad69` + merge фикса
дедупликации окон `ba25344`). Контекст: `docs/design/2026-10-18-rag-completion-plan.md`,
раздел «5. Родитель по правилу»; отчёт on3
`docs/evaluation/experiments/parent-context-window-dedup-on3-2026-10-17.md`.

## Проблема

`PARENT_CONTEXT_ENABLE` (`src/v7/config.py`) подменяет родителем все пассажи
(`replace_parents` в `src/indexing/parent_context.py`, вызов в `src/v7/pack_context.py`).
В on3: контекст ×2.87, цена +39 %, выигрыш по correctness есть, по полноте ссылок нет.
Нужно подменять только пассаж-обрывок: пункт перечня или строку таблицы без вводной
части, перечень, обрезанный по границе чанка.

## Задачи

1. Sidecar для активного снимка
   `/home/petr/projects/ai/regulatory-rag/chroma_db.snapshots/build-8cs1plb3.snapshots/build-j7ceu4r4`
   скриптом `scripts/build_parent_sidecar.py` (снимок только читать). Результат писать в
   `eval/runs/parent_rule_2026-10-18/sidecar/parent_context.json` внутри worktree, НЕ в
   каталог снимка. Если в sidecar нужны признаки для правила (например, что ребёнок —
   элемент перечня или строка таблицы, есть ли у родителя вводная часть), добавь их
   в формат sidecar обратно совместимо; старый формат должен читаться.
2. Режим «родитель по правилу» под флагом: новый параметр в `src/v7/config.py`
   (например, `PARENT_CONTEXT_MODE: Literal["all", "rule"] = "all"`; при
   `PARENT_CONTEXT_ENABLE=False` поведение не меняется). Дефолты не менять: текущее
   поведение on/off должно остаться побайтно прежним. Признаки обрывка — только из
   метаданных чанка (`type`, `element_type`, `parent_section`, `heading_path`, `article`,
   `part`, `table_row_id`) и sidecar, без LLM. TDD: сначала падающие тесты на правило
   (обрывок → родитель, самодостаточный пункт → без замены, таблица, граница чанка).
3. Анализ правила на входах `pack_context` ДО подстановки. Сохранённые финальные
   контексты on3 уже прошли замену и бюджет — для оценки правила не годятся. Собери
   входы офлайн: пассажи из сохранённых трасс/артефактов, если там есть chunk_id до
   замены, иначе — по чанкам эталонной retrieval-разметки
   (`eval/runs/gt_label_j7ceu4r4_2026-10-18/golden_retrieval_labeled.jsonl`) из снимка.
   Посчитай для режимов all и rule: долю заменённых пассажей, суммарный размер
   контекста в символах, примеры 10 замен и 10 отказов от замены с текстом ребёнка.
   Итог — `eval/runs/parent_rule_2026-10-18/analysis.md` + скрипт, который его строит.

## Ограничения

- Никаких платных вызовов: LLM, эмбеддинги, LangSmith, OpenRouter. `.env` не копировать
  и не читать.
- Не трогать каталог снимков и основную рабочую копию `~/projects/ai/regulatory-rag`
  (только чтение снимка и `source_docs`).
- Не пушить. Коммиты в `feat/parent-rule` разрешены, по одному на задачу.
- Гейт: `/home/petr/projects/ai/regulatory-rag/.venv/bin/python -m pytest -m "not integration and not slow" -q`
  — до старта 1809 passed, 3 xfailed; после — не меньше passed, новых падений нет.
- Не менять `tests/dataset.csv`, eval-разметку и файлы единого eval (`eval/ls/*`).

## Отчёт

В конце — кратко на русском: SHA коммитов, что сделано по каждой задаче, цифры анализа
(all vs rule), что не получилось и почему, открытые вопросы.
