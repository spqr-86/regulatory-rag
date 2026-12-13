# Candidate v11 + parents All + snapshot v3.9 — verified-82, generation only, 2026-10-22

Config: prompt generate_answer v11, `V7_PARENT_CONTEXT_ENABLE=true`, `V7_PARENT_CONTEXT_MODE=all`,
`CHROMA_DB_PATH=…/build-hxzkfpv2` (HNSW, no exact search), labels `gt_label_hxzkfpv2_2026-10-22`.
`--skip-judge`: no LLM judges; answers are kept for a later judge pass (`--rejudge`).
LangSmith dataset `regrag-golden/verified` was upserted with hxzkfpv2 labels (G020, G093 chunk ids);
re-upsert mzpk3rmh labels before a baseline run on v3.8. LangSmith traces were not stored
(monthly trace limit, 429); local files are complete.

## Free signals (`triage.py` → `triage.txt`)
82/82 cases, provider cost $0.538, elapsed median 16 s, max 447 s.
retrieval_hit 68/73, doc_cited 71/73, oos_handled 7/7.

## Found so far
- **G066, G098 — runaway reasoning:** generator (deepseek-v4.1-flash) spent 131072 reasoning tokens,
  finish_reason=length, no answer → `generate.failed ValueError`, 6–7 min each. No output cap:
  `OPENROUTER_MAX_TOKENS` unset (`src/infra/llm_factory.py:157`).
- Retrieval misses: G065, G070, G093, G099, G102; document not cited: G093, G156.
- Parent slots lost (`parent_slots_lost>0`) in 12 cases; truncation to 3000 chars in most (by design).

## Manual review (Claude, answers vs `tests/dataset.csv`, no LLM judge), 2026-10-22
Not a calibrated metric: one reviewer, answers read in truncated form (first ~500–1400 chars).
- In-scope 75: **54 correct**, **9 partial/overconfident**, **12 wrong or no answer**; OOS 7/7.
- Wrong / no answer: G060, G065, G066 (fail), G071, G072, G087, G093, G094, G098 (fail), G101, G102, G155.
- Partial: G020, G070, G077, G080, G082, G092, G096, G108, G154.

Bug patterns:
1. **Runaway reasoning** (G066, G098): no `max_tokens`, 131k reasoning, no answer.
2. **False «no direct answer» / «not established»** when the answer follows from the corpus:
   G071, G087 (misses «или уполномоченным им лицом», 772н п.29), G092, G155, G082, G108;
   with retrieval miss: G065 (2464 п.60 not found → «нет ответа»), G093 (Перечень 236 not found).
3. **Categorical wrong conclusion / over-reading a norm**: G060 (journal filled in advance «не
   соответствует»), G072 («не вправе» — no such ban), G094 («и/или» read as «и»), G101 («обязан» —
   GT: no for light accidents), G102 (art. 341.4 agency labour applied to a contractor), G154, G096.
4. **Retrieval misses of the key norm**: G065, G070 (766н п.24), G093, G102.
5. **Citation without document name** in some fragments: «[Фрагмент 1, п. «о»]» (G156 doc_cited=0),
   «[Фрагмент 4]» (G070), «[Фрагмент 8, п.13]» (G058), «[Фрагмент 2]» (G068).
6. Incomplete: G020 gives «1 раз в 2 года» for drivers in general, omits 18.2 (C/D — not specified).
Parent slot loss (12 cases) showed no visible harm in the answers read.
