# Quick Start

## Requirements

- Python 3.11+ (developed on 3.13)
- OpenAI API key — used for embeddings (`text-embedding-3-small`) and the eval judge
  (`gpt-4o`)
- OpenRouter API key — used for generation on both paths
  (`deepseek/deepseek-v4.1-flash` by default)
- Gemini / DeepSeek API key — only if you switch `SIMPLE/COMPLEX_LLM_PROVIDER`

## Install

```bash
git clone https://github.com/spqr-86/regulatory-rag.git
cd regulatory-rag
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configure .env

Copy `.env.example` to `.env` and fill in your keys:

```env
OPENAI_API_KEY=your_openai_key
OPENROUTER_API_KEY=your_openrouter_key
```

Optional overrides (defaults are in `config/settings.py` and `src/v7/config.py`):

```env
# LLM providers (default: openrouter/deepseek-v4.1-flash on both paths)
# SIMPLE_LLM_PROVIDER=openrouter
# SIMPLE_MODEL_NAME=deepseek/deepseek-v4.1-flash
# COMPLEX_LLM_PROVIDER=openrouter
# COMPLEX_MODEL_NAME=deepseek/deepseek-v4.1-flash

# ChromaDB path (default: ./chroma_db)
# CHROMA_DB_PATH=./chroma_db

# V7/V8 pipeline flags (prefix V7_)
# V7_V8_ENABLE_MULTI_QUERY=true

# LangSmith tracing (optional)
# LANGSMITH_API_KEY=your_key
# LANGSMITH_TRACING_V2=true
```

## Index Documents

Place PDF/DOCX files in `source_docs/` and run:

```bash
python index.py
```

`index.py` builds a new candidate under `<CHROMA_DB_PATH>.snapshots/build-*` and leaves
the active database untouched. Every supported input must produce chunks; with
`CORPUS_MANIFEST_PATH`, every listed document must be present and produce chunks,
except ObjectProfile sheets (not indexed). Unlisted files are excluded. Duplicate
basenames are rejected because chunk provenance uses the basename.

Before writing `snapshot-report.json`, the indexer compares all stored texts and
metadata with the parsed corpus. The report records source hashes and chunk counts,
pipeline versions/settings, collection and embedding configuration. A failed build
may leave a partial directory; a directory without this report is not a ready snapshot.
Parser caches are preserved and keyed by content, format and pipeline fingerprint.
Strict indexing rejects partial/error Docling conversion and flattened DOCX fallback.
Each new build also prepares `evidence-structure.json` (source-hashed titles, full
parsed norms and structural part offsets) and `parent_context.json` (snapshot-bound
links from indexed chunks to those same norms). Their checksums are recorded in
`snapshot-report.json`. Structural preparation makes no model or embedding calls.
It splits long articles at part/paragraph boundaries and Markdown tables at row
boundaries, repeating column headers and keeping shared notes. Article siblings
remain a single selection group so that conditions in another part are retained.
Unknown headers, flattened PDF appendices and paragraphs too large to split safely
are recorded as `needs_review`; original indexed chunks remain available. Findings
are attached to the exact parent norm and disable its filtering in the experimental
full-evidence Jev builder. The experimental Jev CLI accepts `--structure` to score
bounded article windows; choosing any window retains the complete original article.
Adjacent short parts are packed without cutting paragraphs. Runtime selection
remains opt-in. Structural readiness is not a measurement of selector or answer quality.
Complete structured Docling JSON is cached under `CACHE_DIR/ir` independently of
chunker/cleaning settings, allowing rechunking without repeating layout/OCR.
Noise removal targets recognized boilerplate lines; legal identifiers and inline
URLs remain intact. Deduplication preserves distinct structural/page locations.

Activation is separate: after reviewing the candidate, set the path and collection
used by the target consumer and restart it. Legacy/API callers use `CHROMA_DB_PATH`
and `CHROMA_COLLECTION_NAME`; Generic search in the combined UI uses
`GENERIC_CHROMA_DB_PATH` and `GENERIC_CHROMA_COLLECTION`; Department mode uses the
selected `DEPARTMENT_V1_*` / `DEPARTMENT_V2_*` bundle. Keep the previous paths for
rollback. Indexing does not switch an already running process;
BM25 is rebuilt from the snapshot loaded at startup. Initial setup also requires
selecting the newly built candidate before launching the app.

New candidates have `snapshot-build.json` and a schema-2 readiness report. The loader
rejects managed candidates without a valid report and verifies path, collection,
embedding model, stored record count and content checksum before returning a store.
The `openai/` model prefix is treated as the OpenRouter alias of the same OpenAI
model. Legacy directories without snapshot markers/reports remain loadable for
compatibility; they have not passed these new readiness checks.

The UI reindex button is hidden unless `ENABLE_UI_REINDEX=true` is set in `.env` — keep it
off for public deployments.

The indexer uses docling `HybridChunker` (`max_tokens=400`, `merge_peers`) to chunk
documents by structural headings and clauses. The shipped index holds 12 regulatory
documents (see [FACTS](reference/FACTS.md#corpus)).

## Run the UI

The root screen is Unit-scoped Q&A. It requires the v2 Department index, corpus manifest and
object-profile source directory:

```bash
DEPARTMENT_QA_MODE=v2 \
CORPUS_MANIFEST_PATH=corpus/manifest.yaml \
SOURCE_DOCS_PATH=./source_docs_dept \
CHROMA_DB_PATH=./chroma_db_dept_v2 \
CHROMA_COLLECTION_NAME=department_demo_v2 \
streamlit run app.py --server.port 8502
```

Open `http://localhost:8502`. Select where to search: `Закон для объекта`,
`ЛНА для объекта`, `Закон + ЛНА для объекта`, or `Общая нормативная база`. The first three
options select a unit. The scoped service runs the shared V7 graph in retrieval-only mode for
the selected external/internal corpora, combines that evidence with the unit's object profile,
and generates one Department answer. External and internal retrieval branches run in
parallel by default (`DEPARTMENT_RETRIEVAL_WORKERS=4`).

`Общая нормативная база` hides unit/profile controls and uses
`GENERIC_CHROMA_DB_PATH` / `GENERIC_CHROMA_COLLECTION` (defaults:
`./chroma_db` / `documents`). Its query goes through the full V7 graph:
`intent_gate → router → rag_simple → evaluate_triage → [rag_complex] → generate_answer`
(insufficient results escalate to `rag_complex`, then answer or abstain).

## Run the API

```bash
uvicorn api:app --port 8503
```

Endpoints: `POST /query` (body `{"question": "..."}`), `POST /retrieve`, `GET /corpus`,
`GET /health`. Full reference: [reference/api](reference/api.md).

## Eval

```bash
python eval/run_v7_eval.py --skip-judge    # pipeline only, no LLM judge (~$0)
python eval/run_v7_eval.py                 # full eval with the gpt-4o judge
python eval/run_v7_eval.py --limit 5       # smoke test
```

Results written to `benchmarks/eval_v7_{date}.jsonl`. See [eval/README.md](../eval/README.md).

## Tests

```bash
pytest -m "not integration and not slow"   # ~1339 fast tests (CI gate; 3 pre-existing
                                            # xfails — see tests/test_agent_tools.py,
                                            # tests/v7/test_state_types.py)
pytest                                      # full suite (~1342 tests, incl. integration/slow)
```
