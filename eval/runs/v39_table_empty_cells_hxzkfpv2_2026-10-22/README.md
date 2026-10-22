# v3.9 table empty cells — snapshot build-hxzkfpv2, 2026-10-22

Snapshot: `build-hxzkfpv2` (pipeline v3.9-table-empty-cells, 12977 chunks, same sources/sha as
`build-mzpk3rmh` v3.8). Built from this worktree (HEAD bb8b89c) with SOURCE_DOCS_PATH/CACHE_DIR/
CHROMA_DB_PATH of the main repo; not activated. Mark «[значение не указано]» in 516 chunks (0 before).
Labels remapped: `../gt_label_hxzkfpv2_2026-10-22/` (379 labels, 377 exact, 2 split, 0 unmapped).
Paid: embeddings ≈$0.1 (estimate), one G020 generation, query embeddings.

## G020 (one run, parent context on, no judges — LangSmith key 401)
`g020_offline.py` → `g020_out.json`. Context has row 18.2 with the mark; answer: 18.1 — 1 раз в 2 года,
18.2 — «периодичность отдельно не указана». Matches reference by manual check; baseline/v10/v11 = 0.

## 22 table questions of 29н (retrieval-only, `table22_snapshots.py` → `table22_report.json`)
| snapshot | hit@1 | hit@3 | hit@5 | hit@12 |
|---|---|---|---|---|
| mzpk3rmh (v3.8) | 18 | 20 | 20 | 21 |
| hxzkfpv2 (v3.9) | 16 | 18 | 18 | 20 |
Deterministic (changed questions rerun twice). Regressions: row 23 rank 1→12, row 27 1→miss
(pool 13→none); chunk texts of 23/27 identical, only other rows gained marks. Gains: 25 27→22, 28 9→8.
Cause not diagnosed. Do not activate before diagnosing 23/27 and golden regression.
