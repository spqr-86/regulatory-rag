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

Manual review of answers vs references — pending.
