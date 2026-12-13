"""V7 RAG pipeline — data contracts and type definitions.

All TypedDicts used across the v7 pipeline are defined here.
This module has zero dependencies on other project code.

Source spec: docs/feature/migration-v7 (lines 182-323).
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, List, Literal, TypedDict

# ─── Data Classes ──────────────────────────────────────────────────────────


@dataclass
class Doc:
    """Represents a document with its text and metadata."""

    id: str
    text: str
    metadata: dict


@dataclass
class ScoredDoc(Doc):
    """Represents a document with an associated score."""

    score: float


# ─── Literal type aliases ────────────────────────────────────────────────────

Intent = Literal["noise", "domain"]
TriageCategory = Literal["sufficient", "borderline", "clearly_bad"]

NextAfterIntent = Literal["end", "router"]
NextAfterRouter = Literal["rag_simple", "clarify_respond"]
NextAfterTriage = Literal["generate", "complex", "abstain"]
NextAfterEvalComplex = Literal["generate", "abstain"]

# ─── Constants ───────────────────────────────────────────────────────────────

ALLOWED_FILTER_KEYS = frozenset(
    {"doc_type", "doc_id", "section", "category", "year", "source_type", "audience"}
)


# ═══════════════════════════════════════════════════════════════════════════════
# STATE SCHEMAS
# ═══════════════════════════════════════════════════════════════════════════════


class RetrievalPlan(TypedDict, total=False):
    """Retrieval parameters. Created by router, updated on escalation.

    Retrieval: top_k, rerank, timeout_ms.
    Hard gates: threshold, min_passages, active/original keyword overlap.
    Soft signals: max_single_doc_ratio.
    Borderline zone: borderline_threshold.
    LLM verifier: min_verifier_confidence — minimum LLM confidence
                  to accept the verdict. Below this → ignore verdict, escalate.
    """

    top_k: int
    rerank: bool
    timeout_ms: int
    threshold: float
    min_passages: int
    min_keyword_overlap: float
    min_keyword_overlap_original: float
    max_single_doc_ratio: float
    borderline_threshold: float
    min_verifier_confidence: float
    # v6.1: router-driven signals
    require_multi_doc: bool  # True for comparison queries → diversity = hard gate
    mmr_lambda: float  # dynamic: 0.9-1.0 factoid, 0.5-0.6 overview


class RetrievalAttempt(TypedDict, total=False):
    """Result of a single retrieval attempt. Append-only.

    attempt_plan: plan snapshot at retrieval time (fix #4).
    metrics: per-attempt diagnostics for offline evaluation.
    """

    retrieval_id: str
    stage: Literal["simple", "complex"]
    passages: List[dict]
    top_score: float
    attempt_plan: dict
    metrics: dict
    retrieval_error: bool  # search failed; empty passages do not mean no matches


class HardGateResult(TypedDict):
    """Result of hard gates ONLY. No triage, no soft signals.

    Used by evaluate_complex (final check).

    Dual overlap: keyword_overlap_active (on active query),
    keyword_overlap_original (on original — drift detection).
    """

    sufficient: bool
    above_threshold: bool
    enough_evidence: bool
    keyword_overlap_ok: bool
    top_score: float
    passage_count: int
    keyword_overlap_active: float
    keyword_overlap_original: float


class SufficiencyResult(TypedDict):
    """Full check result: hard gates + soft signals + triage.

    Used by evaluate_triage (3-way gate).
    """

    sufficient: bool
    above_threshold: bool
    enough_evidence: bool
    keyword_overlap_ok: bool
    diversity_ok: bool
    escalation_hint: bool
    triage: TriageCategory
    top_score: float
    keyword_overlap_active: float
    keyword_overlap_original: float
    passage_count: int
    unique_docs: int
    max_doc_ratio: float


class GapRef(TypedDict):
    """One structured reference named in the retrieved text.

    kind/num come from the same parser cross_ref uses; doc_id is the source
    the reference was named in — resolution is checked per document.
    """

    kind: str
    num: str
    doc_id: str


class TriageGap(TypedDict, total=False):
    """What the triage found missing, as data rather than a message.

    closed/open hold markers of the form "clause:12" — no doc_id, so one
    number named in two documents yields two refs and a single marker.
    """

    kind: Literal["unresolved_ref"]
    refs: List[GapRef]
    closed: List[str]
    open: List[str]


class RAGState(TypedDict, total=False):
    """V7 graph state.

    INPUT:     query (immutable), filters.
    INTERNAL:  intent, plan, retrieval_id, active_query,
               retrieval_attempts, sufficient (DEPRECATED — производное от
               route_decision == "generate").
    OUTPUT:    final_passages, final_score, fallback_passages, fallback_score,
               clarify_message, abstain_reason, sufficiency_details.
    UX:        status_message — progress for frontend streaming.
    """

    # INPUT
    query: str
    filters: dict
    # INTERNAL
    intent: Intent
    plan: RetrievalPlan
    retrieval_id: str
    active_query: str
    expanded_queries: List[str]
    retrieval_attempts: Annotated[List[RetrievalAttempt], operator.add]
    llm_usage: Annotated[
        List[dict], operator.add
    ]  # token usage per LLM call (roadmap 4a)
    parent_context_stats: Annotated[List[dict], operator.add]
    sufficient: bool
    # OUTPUT
    final_passages: List[dict]
    final_score: float
    fallback_passages: List[dict]
    fallback_score: float
    clarify_message: str
    abstain_reason: str
    sufficiency_details: SufficiencyResult
    generation_failed: bool
    generation_error: dict
    answer: str  # synthesised LLM answer (set by generate_answer node)
    triage_gap: TriageGap  # structured gap from legacy triage (#13); not filled by V8
    # ─── Терминальный контракт решения (спек 2026-09-09) ─────────────────
    route_decision: Literal["generate", "complex", "abstain"]
    route_reason: str  # ровно один primary code
    obligations_unmet: List[str]  # ВСЕ невыполненные, не только primary
    obligations_required: List[str]  # какие вообще проверялись
    candidate_context: List[dict]  # вход упаковки
    final_context: List[dict]  # выход; после вердикта неизменяем, его читает генератор
    technical_failure: bool  # сбой retrieval ИЛИ degraded-упаковка
    fallback_snapshot: dict  # Candidate simple-ветки, неизменяемый
    rejected_candidates: List[dict]  # диагностика перебора на complex
    # UX
    status_message: str
