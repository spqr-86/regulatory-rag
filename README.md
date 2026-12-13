# Regulatory RAG — evidence-gated compliance Q&A

Compliance questions in a distributed organisation — is this briefing mandatory, how often,
does it apply to *this* site — need an external regulation, the unit's local act and the facts
of the object at once, and a confident unsupported answer is worse than "I don't know".
**This system answers with citations — or refuses.** The main scenario is a unit asking about
its own object; general regulatory search is a mode of the same screen.

Built by a labour- and fire-safety practitioner who builds LLM systems: the domain and the
problems come from daily compliance work.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![CI](https://github.com/spqr-86/regulatory-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/spqr-86/regulatory-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Frozen held-out compliance Q&A **44 / 48 PASS (91.7%, 1 FAIL)** across 26 Russian OHS & fire-safety acts ·
out-of-corpus hallucination **0 / 7** (`6/7` direct refusal + `1/7` safe general norm with caveat) ·
OOS abstain **7 / 7** · retrieval HR@12 **0.81** / MRR **0.50** (90 practitioner questions) ·
p50 **15.9 s** · **$0.0039 / query** ([eval memo](./docs/evaluation/experiments/2026-12-12-1otruda-eval.md)).

*(Historical note: the 23 September 8.09/10 golden-set score was withdrawn after the [28 September legal audit](./docs/evaluation/golden-set-audit-2026-09-28.md) and replaced by the refreshed 26-act corpus and frozen `1otruda` benchmark above.)*

📖 [Evaluation report](./docs/evaluation/README.md) · [FACTS](./docs/reference/FACTS.md) ·
[design decisions](./docs/explanation/design-decisions.md) · [all docs](./docs/README.md) ·
[Russian README →](./README_RU.md)

---

## Demo

Screenshots of the live Streamlit UI (DeepSeek V4.1 Flash, 23.09.2026). The UI is in Russian;
the unit data is synthetic.

![Unit-scoped question: the answer cites the norms, then asks for the missing fact](docs/assets/demo/unit-depot.gif)

*A warehouse asks when its fire escape must be tested: the system cites the norm and the local act,
sees the last test date is unknown and asks for it. The ~90 s wait for the answer is cut.*

| General regulatory base — direct answer | General regulatory base — direct answer |
|---|---|
| [<img src="docs/assets/demo/01-generic-internship.png" width="400">](docs/assets/demo/01-generic-internship.png) | [<img src="docs/assets/demo/02-generic-microenterprise.png" width="400">](docs/assets/demo/02-generic-microenterprise.png) |
| Minimum on-the-job internship length: answer citing the section of each of two sources. | Knowledge check at a micro-enterprise without a commission: yes, with the exact clause. |
| **Unit (warehouse) — `needs_context`** | **Unit (office) — `needs_context`** |
| [<img src="docs/assets/demo/03-department-depot.png" width="400">](docs/assets/demo/03-department-depot.png) | [<img src="docs/assets/demo/04-department-office.png" width="400">](docs/assets/demo/04-department-office.png) |
| Stair test deadline depends on the last test date, which the unit sheet marks unknown — the system shows the norm and the known facts and asks for the date instead of guessing. | Extinguishers and evacuation plan depend on building headcount and room categories the sheet does not record — the answer is withheld, the missing facts are asked for. |

---

## How it works

```mermaid
flowchart TD
    subgraph Ingestion ["1 · Indexing (offline)"]
        direction LR
        Docs[PDF / DOCX] --> Parse[Docling<br/>parser] --> Chunk[Chunks<br/>≤ 400 tokens] --> Embed[Embeddings] --> DB[(ChromaDB)]
    end

    subgraph V7 ["2 · Answering (LangGraph)"]
        direction TB
        Q[Question] --> Gate{In domain?}
        Gate -->|no| Abstain[Abstain]
        Gate -->|yes| Router[Query rewrite<br/>glossary + multi-query]
        Router --> Simple[Fast search<br/>hybrid top-12 + rerank]
        Simple --> Triage{Enough<br/>evidence?}
        Triage -->|yes| Gen[Answer<br/>with sources]
        Triage -->|no| Complex[Deep search<br/>top-60 + MMR]
        Complex --> Eval{Enough<br/>evidence?}
        Eval -->|yes| Gen
        Eval -->|no| Abstain
    end

    Ingestion -. index used by search .-> V7
```

- **No LLM routing** — every branch is a deterministic score threshold; the same query takes
  the same path twice.
- **Abstain over hallucinate** — the answer is released only after a sufficiency gate; missing
  cross-referenced clauses are pulled in before escalating ([triage](./docs/explanation/triage.md)).
- **Two-stage retrieval** — the fast path handles ~80% of questions; deep search runs only when
  the gate says the evidence is thin.

---

## Metrics

Current verified end-to-end metrics (2026-12-12, 26-act snapshot `build-x7y10jem`, DeepSeek V4.1 Flash `effort=low`, manual legal review — [memo](./docs/evaluation/experiments/2026-12-12-1otruda-eval.md)):

| Metric | Value | Measured on |
|---|---|---|
| End-to-end PASS / PARTIAL / FAIL (frozen) | **44 / 3 / 1 (91.7% PASS)** | `1otruda` frozen `held-out` (48 practitioner Q&A, SHA-256 locked, never tuned on) |
| End-to-end PASS / PARTIAL / FAIL (dev) | **41 / 7 / 1 (83.7% PASS)** | `1otruda` `dev` (49 cases; up from 34/49 baseline, 8→1 FAIL) |
| Out-of-corpus honesty (absent NPA) | **0 / 7 hallucinations** | `external_only` (7 cases; 6 direct refusals + 1 safe general norm w/ caveat) |
| OOS abstain rate | **7 / 7 (1.00)** | `verified-82` out-of-scope subset (per-doc domain gate) |
| Retrieval HR@5 / HR@12 / MRR (hybrid) | 0.63 / 0.81 / 0.50 | 90 practitioner questions (pre-K2-v2 backbone baseline) |
| Latency p50 | **15.9 s** (`held-out`) | per query, end to end (simple 75% / complex 25%) |
| Cost / query | **$0.0039** (`$0.188` / 48) | provider token usage, `src/pricing.py` rate card |

*(Historical 23 September golden-set numbers on the superseded key are kept in [evaluation report](./docs/evaluation/README.md) and [FACTS](./docs/reference/FACTS.md).)*

**What the measurements showed**
([experiments](./docs/evaluation/experiments/README.md)):
- Hybrid retrieval was kept on measured grounds: BM25-only is disqualified, vector vs hybrid is
  a near-tie ([memo](./docs/evaluation/experiments/retrieval-backbones.md)).
- DeepSeek V4.1 Flash is the cheapest of six tested models to pass all four adversarial
  threshold traps ([memo](./docs/evaluation/experiments/cheap-model-selection.md)); a 5× latency
  regression it brought was traced to the provider's default reasoning effort and fixed
  ([memo](./docs/evaluation/experiments/golden-set-effort-low.md)).
- Rejected after measurement and documented: tuning `RRF_K`, 81 alternative gate threshold
  profiles, norm-to-field markup.

---

## Unit-scoped Q&A

Questions asked **by a specific unit** about its own object, answered over company-wide
legislation, the unit's local acts and the unit's object sheet. The sheet is not ranked as a
norm: it is parsed into a structured profile and passed to the prompt whole, so the answer can
quote object facts and apply a norm to them. Missing facts are asked for, not guessed.

`answered` means **"citations checked"**, not "content verified": every cited id exists, both
norm levels are present, and a deterministic gate rejects a conclusion built on a field the
sheet marks unknown. Whether the cited text supports the claim is measured in eval, not
enforced at runtime. Design: [spec](./docs/design/2026-09-14-department-qa-mvp-design.md) ·
[object profile](./docs/design/2026-09-15-object-profile-design.md) ·
[results](./docs/evaluation/experiments/department-qa-object-profile.md).

---

## Quick start

```bash
git clone https://github.com/spqr-86/regulatory-rag.git && cd regulatory-rag
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
cp .env.example .env            # OPENROUTER_API_KEY (LLM) + OPENAI_API_KEY (embeddings, judge)
python index.py                 # PDF/DOCX from source_docs/ → ChromaDB
streamlit run app.py --server.port 8502    # UI
uvicorn api:app --port 8503                 # REST API, docs at /docs
```

The unit-scoped screen needs its manifest and object profiles:
[getting started](./docs/getting-started.md#run-the-ui). LLM, embeddings, reranker and vector
store are swappable via `.env` ([configuration](./docs/reference/configuration.md)).

**Monitoring** (optional): `docker compose up -d` brings up Postgres + Grafana; every query
becomes a row with cost, latency, route and 👍/👎
([how-to](./docs/how-to/run-monitoring-stack.md)).

[<img src="docs/assets/grafana-queries.png" width="800">](docs/assets/grafana-queries.png)

---

## Stack

| Layer | Technology |
|-------|-----------|
| Orchestration | LangGraph (deterministic graph) |
| LLM | OpenRouter `deepseek/deepseek-v4.1-flash` (both paths); OpenAI, Gemini, DeepSeek, OpenRouter configurable per path |
| Embeddings | OpenAI text-embedding-3-small (local sentence-transformers optional) |
| Vector store | ChromaDB |
| Reranking | CrossEncoder (sentence-transformers); FlashRank selectable |
| ETL | Docling (PDF/DOCX → chunks), HybridChunker |
| Evaluation | custom LLM-as-judge (faithfulness, relevance, correctness) + IR metrics (HR@k, MRR) |
| Monitoring | Postgres + Grafana (docker compose), events written from inside the graph |
| UI | Streamlit |

---

## Limitations

- **Small samples:** out-of-scope 7 questions, units 9, threshold traps 4 — sanity
  checks, not guarantees.
- **The judge is not independently validated** (`gpt-4o`, on the [roadmap](./docs/roadmap.md)).
- **Answer relevance only just clears its target** (0.853): it fell from 0.887 with the
  low-reasoning-effort fix that cut latency.
- **Latency is still ~2× the earlier GPT-4o-mini baseline** (p50 9.5 s vs 4.5 s).
- **`answered` checks citations, not content** — content is measured in eval.
- **Tables from Order 29н lose their header when chunked**
  ([#64](https://github.com/spqr-86/regulatory-rag/issues/64)).
- **Unit-scoped queries are logged at zero cost**
  ([#66](https://github.com/spqr-86/regulatory-rag/issues/66)); 👍/👎 counts are in single digits.
- **Unit data is synthetic; the demo stand is localhost-only**, there is no public demo.

---

## Project status

Portfolio MVP complete (2026-09-21): evidence-gated pipeline, hybrid retrieval, unit-scoped
Q&A, offline evaluation and online telemetry. Deployed on a VPS as a localhost-only service.
Post-MVP backlog: [roadmap](./docs/roadmap.md) · [changelog](./CHANGELOG.md).

**Author:** Petr Baldaev — [LinkedIn](https://linkedin.com/in/petr-baldaev-b1252b263/) · [GitHub](https://github.com/spqr-86)
