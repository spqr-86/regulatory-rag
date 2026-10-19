# Проверка офлайн-части parent rule

База: `31e8a05`. Sidecar: коммит `51bc2b0`; режим rule: `8ea5101`.

- Исходный гейт на архиве базы: **1809 passed, 3 xfailed**, 5 deselected.
- Итоговый гейт: **1834 passed, 3 xfailed**, 5 deselected; 13 warnings.
- Команда гейта: `/home/petr/projects/ai/regulatory-rag/.venv/bin/python -m pytest -m "not integration and not slow" -q`.
- Проверки TDD: сначала отсутствующий extractor; затем отсутствующие параметры rule/external sidecar; затем отсутствующий analyzer; отдельно воспроизведён перекос выборки примеров к одной причине отказа. После реализации все проверки проходят.
- Ruff по девяти затронутым Python-файлам и `git diff --check`: без ошибок.
- Повтор анализа: SHA-256 файлов `analysis.md` и `analysis.json` совпал.
- Сравнение с исходными `parent_context.py`/`pack_context.py` из `31e8a05`: результаты pack_context (JSON без пересортировки ключей) и ключи кеша побайтно совпали на всех 183 пакетах / 467 пассажах отдельно для off и on/all. В обе версии загружен один legacy-v2 sidecar без новых признаков; неизменяемый fingerprint снимка вычислен один раз для всего сравнения. Входные пассажи не мутировали.
- `tests/dataset.csv`, `eval/ls/*`, исходная retrieval-разметка: без изменений относительно базы.

В sandbox локальный Starlette TestClient зависает при передаче задачи между потоками.
Изолированный API-тест вне sandbox прошёл; полный гейт выполнен там же. Во всех
тестовых запусках и запусках рабочих скриптов отдельный `sitecustomize` из `/tmp` запрещал открывать `.env` и выполнять
сетевые connect/DNS/sendto (локальный Unix IPC разрешён). Трассировка провайдеров отключена.
Изменений окружения проекта для этого не потребовалось.

Безопасное воспроизведение сборки sidecar из корня worktree:

```bash
/home/petr/projects/ai/regulatory-rag/.venv/bin/python scripts/build_parent_sidecar.py \
  --snapshot /home/petr/projects/ai/regulatory-rag/chroma_db.snapshots/build-8cs1plb3.snapshots/build-j7ceu4r4 \
  --source-docs /home/petr/projects/ai/regulatory-rag/source_docs \
  --output eval/runs/parent_rule_2026-10-18/sidecar/parent_context.json
```

Builder и analyzer блокируют создание сетевых сокетов и открывают SQLite только
с `mode=ro`. Проверка логического SHA-256 до/после сборки и анализа обнаруживает
смену снимка. Отдельный CLI-тест подтверждает, что внешний `--output` не меняет
содержимое файлов тестового снимка. Sidecar активного снимка записан только в worktree.

Платные генерации/эмбеддинги, LangSmith/OpenRouter, push не запускались.
