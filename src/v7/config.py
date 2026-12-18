# src/v7/config.py
"""V7 RAG pipeline — configuration.

All thresholds and limits externalized via pydantic-settings.
Env vars use V7_ prefix (e.g. V7_HARD_GATE_THRESHOLD=0.80).
"""

from __future__ import annotations

# ANCHOR: environment → validated V7 limits and opt-in parent context policy.
# all/disabled defaults preserve the existing packing path; rule needs evidence.
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class V7Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="V7_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Simple path (rag_simple) ───────────────────────────────────────────
    # ChromaDB L2→similarity formula: 1/(1+d). Relevant docs score ~0.44–0.56.
    # Acceptance threshold: >= 0.50 = clearly relevant (direct to generate).
    # Soft floor: [0.38, 0.50) = uncertain → borderline → rag_complex.
    # Below 0.38 = garbage → clearly_bad → rag_complex.
    HARD_GATE_THRESHOLD: float = 0.50  # plan.threshold (similarity acceptance gate)
    # ДИАГНОСТИЧЕСКИЙ, не управляющий: разделяет borderline и clearly_bad,
    # но обе категории идут в rag_complex. На долю эскалаций не влияет —
    # влияет только на текст abstain. Из калибровочной сетки #9 исключён.
    TRIAGE_SOFT_THRESHOLD: float = 0.38  # plan.borderline_threshold (floor)
    MIN_PASSAGES: int = 5  # plan.min_passages
    # Russian adj/noun lemmas differ ("лестничный"≠"лестница") → keep low
    MIN_KEYWORD_OVERLAP_ACTIVE: float = 0.15  # plan.min_keyword_overlap
    MAX_SINGLE_DOC_RATIO: float = 0.8  # plan.max_single_doc_ratio
    SIMPLE_TOP_K: int = 12  # plan.top_k
    SIMPLE_TIMEOUT_MS: int = 250  # plan.timeout_ms
    # Продуктовая политика: пустая simple-выдача или нулевой overlap по обоим
    # запросам → прямой abstain, не оплачивая complex (×22 по цене).
    # False → те же случаи уходят в complex с кодами *_escalated.
    ABSTAIN_ON_EMPTY_EVIDENCE: bool = True

    # ── Complex path (rag_complex) ────────────────────────────────────────
    COMPLEX_THRESHOLD: float = 0.35  # min threshold for complex (floor, ≤ simple)
    COMPLEX_MIN_PASSAGES: int = 8  # plan.min_passages for slow path
    # Russian morphology: adjective and noun lemmas often differ for the same root.
    # 0.20 is enough to detect real OOS (0-overlap) without blocking domain queries.
    COMPLEX_MIN_KW_OVERLAP: float = 0.20  # plan.min_keyword_overlap for slow path
    COMPLEX_MAX_SINGLE_DOC_RATIO: float = 0.7
    COMPLEX_BORDERLINE_THRESHOLD: float = 0.30
    COMPLEX_TOP_K: int = 60  # plan.top_k for slow path
    # Потолок итоговой выдачи complex-ветки: столько чанков видит генератор,
    # и выше этого k Hit Rate для complex_final не определён (issue #10).
    FINAL_MERGE_TOP_K: int = 24  # merged candidate size (evaluate_complex)
    RERANK_CANDIDATE_CAP: int = (
        100  # hard limit on CrossEncoder input; prevents O(n) blowup on large section fetches
    )
    COMPLEX_TIMEOUT_MS: int = 1200

    # ── Retrieval engine ──────────────────────────────────────────────────
    RRF_K: int = 60
    MMR_LAMBDA: float = 0.7

    # ── Keyword overlap (dual) ────────────────────────────────────────────
    MIN_KEYWORD_OVERLAP_ORIGINAL: float = 0.10  # drift detection, even looser

    # ── LLM & Limits ──────────────────────────────────────────────────────
    MAX_REWRITE_ATTEMPTS: int = 2
    # Потолок числа чанков, которые видит генератор. Применяется в pack_context —
    # единственном владельце обрезки. Значение 30 сохраняет прежний фактический
    # контракт bridge._generate и не режет simple top-12 до проверки/эскалации.
    # Реальный размер дополнительно ограничен PACK_TOKEN_BUDGET.
    MAX_CHUNKS_FOR_LLM: int = 30
    # Потолок пассажей вместе с их заголовками, в токенах (приближение len//4).
    # Упаковка отбрасывает всё, что не влезает, включая первый пассаж.
    PACK_TOKEN_BUDGET: int = 60000
    PARENT_CONTEXT_ENABLE: bool = False
    PARENT_CONTEXT_MODE: Literal["all", "rule"] = "all"
    # Empty keeps the snapshot-local sidecar; offline runs can use an external file.
    PARENT_SIDECAR_PATH: str = ""
    PARENT_MAX_CHARS: int = 3000
    # Потолок СОБРАННОГО промпта (шаблон + запрос + контекст). Превышение —
    # ошибка на стадии сборки, а не тихая обрезка (спек §1).
    PROMPT_TOKEN_BUDGET: int = 70000
    VERIFIER_CONFIDENCE_ANCHOR: float = 0.7  # plan.min_verifier_confidence

    # ── Anti-injection ────────────────────────────────────────────────────
    COVERAGE_DROP_PCT: float = 0.30
    MAX_INPUT_LENGTH: int = 2000
    BLOCKED_PATTERNS: list[str] = [
        "ignore previous",
        "system prompt",
        "you are now",
    ]

    # ── V8 Multi-Query Expand ───────────────────────────────────────────────
    V8_ENABLE_MULTI_QUERY: bool = False
    V8_EXPAND_N: int = 3  # number of query reformulations to generate

    # ── Domain Gate ───────────────────────────────────────────────────────
    DOMAIN_GATE_THRESHOLD: float = 0.0  # cosine similarity floor; 0.0 = disabled

    # ── Tabular Catalog Retrieval ─────────────────────────────────────────
    # Hard per-query quota for passages fetched from the separate catalogs
    # collection (config/catalog_docs.yaml) so tabular entries never crowd core NПА.
    CATALOG_TOP_K: int = 4

    # ── Visual Proof ──────────────────────────────────────────────────────
    # Off in public serverless deployments where source PDFs are not mounted.
    ENABLE_VISUAL_PROOF: bool = True

    # ── Monitoring (module 05) ────────────────────────────────────────────
    # Off → the runner calls the graph and writes nothing at all (issue #17).
    TELEMETRY_ENABLED: bool = True
    # Where events land: the always-available journal, or the Postgres of #15.
    # JSONL stays the default — it needs no stack running (issue #23).
    TELEMETRY_WRITER: Literal["jsonl", "postgres"] = "jsonl"
    TELEMETRY_JSONL_PATH: str = "logs/events.jsonl"
    # Empty → built from the POSTGRES_* variables docker-compose.yml reads.
    TELEMETRY_PG_DSN: str = ""


v7_config = V7Config()
