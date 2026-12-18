"""Bridge: adapt existing ChromaDB vector store for v7 pipeline.

Responsibilities:
1. Wrap ChromaDB's similarity_search_with_score -> v7 dict format
2. Build BM25 corpus from ChromaDB docs
3. Inject search functions into rag_simple / rag_complex nodes
4. Inject FlashRank reranker into rag_complex
5. Inject LLM-backed generate and expand functions
"""

# ANCHOR: Production adapters between storage/LLM clients and the v7 graph.
# Inputs are backend results and packed passages; outputs are injected search,
# rerank, expansion, and generation callables with normalized usage records.
# Generation retries a length-truncated response once, retaining both usage records.

from __future__ import annotations

import time
from typing import Callable, List

import structlog
from langchain_core.messages import HumanMessage

from src.backends.vector_store import (
    VectorStoreBackend,
)  # noqa: F401 — used in isinstance checks
from src.infra.llm_factory import (
    get_complex_llm,
    get_fallback_llm,
    get_simple_llm,
)  # noqa: F401
from src.infra.parsers import (
    extract_text,
)  # noqa: F401  # used by other make_*_fn
from src.infra.prompt_manager import PromptManager
from src.v7 import pack_context as pack_context_mod
from src.v7.catalog_router import match_catalog_sources
from src.v7.config import v7_config
from src.v7.context_format import format_generation_context
from src.v7.cross_ref import expand_cross_references
from src.v7.nlp_core import (
    BM25_CATALOGS_PREBUILT_FILENAME,
    BM25_PREBUILT_FILENAME,
    BM25Index,
    init_bm25_index,
    load_prebuilt_bm25,
    rrf_merge,
)
from src.v7.nodes import generate_answer as generate_answer_mod
from src.v7.nodes import rag_complex as rag_complex_mod
from src.v7.nodes import rag_simple as rag_simple_mod
from src.v7.nodes import visual_enrichment as visual_enrichment_mod
from src.v7.reranker import shared_reranker
from src.v7.runtime import (
    V7Runtime,
    capture_legacy_runtime,
    empty_search,
    legacy_runtime_lock,
)
from src.v7.scope_filter import matches_filter
from src.v7.usage import LLMUsage, usage_from_response

logger = structlog.get_logger()
_pm = PromptManager()

# Module-level RLock protecting init_v7_from_chroma.
# Concurrent calls serialize to prevent readers observing a half-initialized
# pipeline state (7 set_*_fn injectors + BM25 build are not atomic individually).
_init_lock = legacy_runtime_lock


def _doc_to_passage(text: str, meta: dict, score: float = 0.0) -> dict:
    """Build a v7 passage dict, lifting chunk_id from metadata to top level.

    Centralises passage construction from a Chroma/backend result so RRF fusion
    and dedup key on document identity (see nlp_core.passage_identity).
    """
    passage = {
        "text": text,
        "metadata": meta,
        "score": score,
        "doc_id": meta.get("source", "unknown"),
    }
    if "chunk_id" in meta:
        passage["chunk_id"] = meta["chunk_id"]
    return passage


def make_visual_proof_fn() -> Callable[[str, int, list, str], str]:
    """Create a visual proof function for v7 visual_enrichment node.

    Wraps _visual_proof_impl from agent_tools.
    Signature: fn(source, page_no, bbox, mode) -> str (path or analysis text).
    Returns None if agent_tools is unavailable.
    """
    try:
        from src.agent_tools import _visual_proof_impl
    except ImportError:
        logger.warning(
            "make_visual_proof_fn: src.agent_tools not available, visual enrichment disabled"
        )
        return None  # type: ignore[return-value]

    def _visual_proof(source: str, page_no: int, bbox: list, mode: str = "show") -> str:
        return _visual_proof_impl(source, page_no, bbox, mode)

    return _visual_proof


def make_rerank_fn(
    model_name: str = "ms-marco-MiniLM-L-12-v2",
    cache_dir: str = ".reranker_cache",
) -> Callable[[str, List[dict], int], List[dict]]:
    """Share a lazy FlashRank model across graph instances."""
    import os

    from config.settings import settings

    return shared_reranker(
        ("flashrank", model_name, os.path.abspath(cache_dir)),
        lambda: _load_rerank_fn(model_name, cache_dir),
        wait_timeout_s=settings.REQUEST_TIMEOUT,
    )


def _load_rerank_fn(model_name, cache_dir):
    """Create a FlashRank reranker function for v7 rag_complex.

    Signature: fn(query, passages, top_k) -> passages (reranked, ≤ top_k items).
    Each passage must have a 'text' key.

    Preserves original vector_score so downstream MMR/gates use vector scores
    (FlashRank scores are not calibrated for thresholds — see CLAUDE.md session 22).
    """
    from flashrank import Ranker, RerankRequest

    _ranker = Ranker(model_name=model_name, cache_dir=cache_dir)

    def _rerank(query: str, passages: List[dict], top_k: int) -> List[dict]:
        if not passages:
            return passages

        # Build indexed map for O(1) lookup after rerank
        text_to_original = {p.get("text", ""): p for p in passages}
        passages_for_ranker = [{"text": p.get("text", "")} for p in passages]
        rerank_request = RerankRequest(query=query, passages=passages_for_ranker)
        results = _ranker.rerank(rerank_request)

        reranked: List[dict] = []
        for result in results[:top_k]:
            original = text_to_original.get(result["text"], {})
            vector_score = original.get("vector_score", original.get("score", 0.0))
            rerank_score = round(float(result["score"]), 4)
            reranked.append(
                {
                    **original,
                    "vector_score": vector_score,
                    "rerank_score": rerank_score,
                    "score": rerank_score,
                }
            )
        return reranked

    return _rerank


def make_crossencoder_rerank_fn(
    model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    batch_size: int = 32,
) -> Callable[[str, List[dict], int], List[dict]]:
    """Share a lazy CrossEncoder using the existing default device selection."""
    from config.settings import settings

    return shared_reranker(
        ("crossencoder", model_name, "auto", batch_size),
        lambda: _load_crossencoder_rerank_fn(model_name, batch_size),
        wait_timeout_s=settings.REQUEST_TIMEOUT,
    )


def _load_crossencoder_rerank_fn(model_name, batch_size):
    """CrossEncoder reranker with sigmoid normalization to [0, 1].

    Multilingual (works on Russian). Raw logits (~-5..+7) are squashed via
    sigmoid so triage thresholds calibrated on FlashRank (HARD=0.50, SOFT=0.38)
    keep their meaning.
    """
    import math

    from sentence_transformers import CrossEncoder

    _model = CrossEncoder(model_name)

    def _sigmoid(x: float) -> float:
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    def _rerank(query: str, passages: List[dict], top_k: int) -> List[dict]:
        if not passages:
            return passages

        t0 = time.perf_counter()
        pairs = [(query, p.get("text", "")) for p in passages]
        raw_scores = _model.predict(pairs, batch_size=batch_size)
        t_predict = time.perf_counter() - t0

        scored = [(p, _sigmoid(float(s))) for p, s in zip(passages, raw_scores)]
        scored.sort(key=lambda item: item[1], reverse=True)

        reranked: List[dict] = []
        for original, score in scored[:top_k]:
            vector_score = original.get("vector_score", original.get("score", 0.0))
            rerank_score = round(score, 4)
            reranked.append(
                {
                    **original,
                    "vector_score": vector_score,
                    "rerank_score": rerank_score,
                    "score": rerank_score,
                }
            )
        logger.info(
            "rerank.timing",
            candidates=len(passages),
            top_k=top_k,
            predict_s=round(t_predict, 3),
        )
        return reranked

    return _rerank


def make_vector_search_fn(vector_store) -> Callable[..., List[dict]]:
    """Create a v7-compatible vector search function from ChromaDB store.

    v7 interface: fn(query, filters=None, top_k=12, **kwargs) -> list[dict]
    Each dict has: text, metadata, score.
    """

    def _search(
        query: str,
        filters: dict | None = None,
        top_k: int = 12,
        embedding: list[float] | None = None,
        **kwargs,
    ) -> List[dict]:
        t0 = time.perf_counter()
        if embedding is None:
            docs_and_scores = vector_store.similarity_search_with_score(
                query, k=top_k, filter=filters or None
            )
        else:
            docs_and_scores = vector_store.similarity_search_by_vector_with_score(
                embedding, k=top_k, filter=filters or None
            )
        logger.info(
            "vector_search.timing",
            top_k=top_k,
            search_s=round(time.perf_counter() - t0, 3),
        )
        results = []
        for doc, distance in docs_and_scores:
            # ChromaDB returns L2 distance (0..inf). Convert to similarity (0..1).
            similarity = round(1.0 / (1.0 + distance), 4)
            meta = dict(doc.metadata)
            if filters and not matches_filter(meta, filters):
                logger.warning("vector_search dropped out-of-scope backend result")
                continue
            passage = {
                "text": doc.page_content,
                "metadata": meta,
                "score": similarity,
                "vector_score": similarity,
                "doc_id": meta.get("source", "unknown"),
            }
            # Lift chunk_id to top level for RRF fusion / dedup identity.
            if "chunk_id" in meta:
                passage["chunk_id"] = meta["chunk_id"]
            results.append(passage)
        return results

    return _search


def make_section_fetch_fn(
    vector_store,
    max_section_chunks: int = 50,
    anchor_count: int = 3,
) -> Callable[[List[dict]], List[dict]]:
    """Create a section-aware expander from ChromaDB store.

    Takes the top N anchor passages, extracts parent_section + source from each,
    and fetches all chunks from those sections (up to max_section_chunks per anchor).
    Multiple anchors help when the answer is scattered across sections from
    different sources (e.g. ст.229 ТК + 223н разд.III for one question).
    Returns passages not already in the input list.
    """

    def _fetch_one_section(
        section: str, source: str, filters: dict | None
    ) -> List[dict]:
        if not section or not source:
            return []
        try:
            if isinstance(vector_store, VectorStoreBackend):
                docs = vector_store.get_by_filter_bounded(
                    {
                        **(filters or {}),
                        "parent_section": section,
                        "source": source,
                    },
                    max_results=max_section_chunks,
                )
                return [
                    _doc_to_passage(d.page_content, dict(d.metadata or {}))
                    for d in docs
                    if matches_filter(dict(d.metadata or {}), filters)
                ]
            col = vector_store._collection
            results = col.get(
                where={
                    "$and": [
                        {"parent_section": {"$eq": section}},
                        {"source": {"$eq": source}},
                    ]
                },
                include=["documents", "metadatas"],
                limit=max_section_chunks,
            )
            extra = []
            for doc, meta in zip(results["documents"], results["metadatas"]):
                extra.append(_doc_to_passage(doc, dict(meta or {})))
            return extra
        except Exception as exc:
            logger.warning("section_fetch failed: %s", exc)
            return []

    def _fetch_section(
        passages: List[dict], *, filters: dict | None = None
    ) -> List[dict]:
        if not passages:
            return []
        seen_sections: set[tuple[str, str]] = set()
        out: List[dict] = []
        for anchor in passages[:anchor_count]:
            meta = anchor.get("metadata", {})
            section = (meta.get("parent_section") or "").strip()
            source = meta.get("source", "")
            key = (section, source)
            if not section or not source or key in seen_sections:
                continue
            seen_sections.add(key)
            out.extend(_fetch_one_section(section, source, filters))
        return out

    return _fetch_section


def model_name_of(llm) -> str:
    """Model id of a chat model, whatever the provider calls the attribute.

    OpenAI/DeepSeek expose ``model_name``, Gemini exposes ``model``. Unknown is
    a label, not an exception: usage accounting must never break a query.
    """
    for attr in ("model_name", "model"):
        value = getattr(llm, attr, None)
        if isinstance(value, str) and value:
            return value
    return "unknown"


def _zero_usage(model: str, node: str) -> LLMUsage:
    """Zero counters for a skipped call; failures must separately mark unknown usage."""
    return {
        "model": model,
        "node": node,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "provider": "",
    }


def make_expand_fn(llm, n: int = 3) -> Callable[..., tuple]:
    """Create an LLM-backed query expansion function for V8 multi-query expand.

    Signature: fn(query: str, n: int) -> (list[str], LLMUsage) — alternatives
    plus the token usage of the call (roadmap 4a). On failure returns an empty
    list with zero usage (caller falls back to single-query mode).
    """

    model = model_name_of(llm)

    def _expand(query: str, n: int = n) -> tuple:
        prompt = _pm.render("query_expand", query=query, n=n)
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            raw = extract_text(response.content).strip()
            alternatives = [line.strip() for line in raw.splitlines() if line.strip()]
            return alternatives[:n], usage_from_response(response, model, "expand")
        except Exception as exc:
            logger.warning("LLM expand failed: %s", exc)
            return [], _zero_usage(model, "expand")

    return _expand


class GenerationTruncatedError(ValueError):
    """Both generation attempts exhausted their output budget."""


def _is_transient_provider_error(exc: Exception) -> bool:
    """Return True for timeout, rate-limit (429), connection, or 5xx errors.

    Never treat 400/401/403/404/422 client bugs or validation errors as transient.
    """
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        status_code = getattr(resp, "status_code", None)
    if isinstance(status_code, int):
        return status_code == 429 or status_code >= 500
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__
    return name in {
        "APITimeoutError",
        "APIConnectionError",
        "RateLimitError",
        "InternalServerError",
        "ReadTimeout",
        "ConnectTimeout",
        "ConnectError",
        "TimeoutException",
        "ServiceUnavailable",
        "TooManyRequests",
    }


def make_generate_fn(llm, backend=None, *, fallback_llm=None) -> Callable[..., tuple]:
    """Create an LLM-backed answer generation function for v7 generate_answer node.

    Signature: fn(query, active_query, passages) -> (answer_text, usage).
    A single call returns LLMUsage; a length retry or transient fallback returns
    multiple records, as accepted by usage.unpack. All billed attempts survive
    even on failure.
    ``backend`` is no longer used for cross-reference expansion: that belongs to
    ``pack_context``. The parameter remains for backward-compatible call sites.
    """

    model = model_name_of(llm)

    def _invoke_once(client, client_model: str, prompt: str, n_passages: int):
        usage: LLMUsage = {
            **_zero_usage(client_model, "generate"),
            "n_passages": n_passages,
        }
        started = time.perf_counter()
        response = client.invoke([HumanMessage(content=prompt)])
        usage.update(usage_from_response(response, client_model, "generate"))
        usage["finish_reason"] = (
            getattr(response, "response_metadata", None) or {}
        ).get("finish_reason")
        usage["usage_unknown"] = not bool(
            getattr(response, "usage_metadata", None)
            or (getattr(response, "response_metadata", None) or {}).get("token_usage")
        )
        return response, usage, time.perf_counter() - started

    def _generate(query: str, active_query: str, passages: List[dict]) -> tuple:
        usage = {**_zero_usage(model, "generate"), "n_passages": 0}
        attempted = False
        response = None
        usages: list[LLMUsage] = []
        prompt = ""
        try:
            if not passages:
                raise ValueError("Empty generation context")
            prompt = _pm.render(
                "generate_answer",
                query=query,
                context=format_generation_context(passages),
                passages_count=len(passages),
            )
            if len(prompt) // 4 > v7_config.PROMPT_TOKEN_BUDGET:
                raise ValueError("prompt budget exceeded")
            for attempt in range(2):
                attempted = True
                response = None
                usage = {
                    **_zero_usage(model, "generate"),
                    "n_passages": len(passages),
                }
                usages.append(usage)
                started = time.perf_counter()
                response = llm.invoke([HumanMessage(content=prompt)])
                # Reasoning is billed even when no visible content is returned.
                usage.update(usage_from_response(response, model, "generate"))
                usage["finish_reason"] = (
                    getattr(response, "response_metadata", None) or {}
                ).get("finish_reason")
                usage["usage_unknown"] = not bool(
                    getattr(response, "usage_metadata", None)
                    or (getattr(response, "response_metadata", None) or {}).get(
                        "token_usage"
                    )
                )
                if usage["finish_reason"] in ("length", "MAX_TOKENS"):
                    if attempt == 0:
                        logger.warning(
                            "generate.length_retry",
                            model=model,
                            completion_tokens=usage["completion_tokens"],
                        )
                        continue
                    raise GenerationTruncatedError("Generation output truncated")
                answer = extract_text(response.content).strip()
                if not answer:
                    raise ValueError("Empty generation response")
                logger.info(
                    "generate.timing.llm",
                    llm_s=round(time.perf_counter() - started, 3),
                    completion_tokens=usage["completion_tokens"],
                    reasoning_tokens=usage["reasoning_tokens"],
                    provider=usage["provider"],
                    answer_chars=len(answer),
                )
                return answer, usages if len(usages) > 1 else usage
        except Exception as exc:
            logger.warning("generate.failed", error_type=type(exc).__name__)
            usage.update(
                generation_failed=True,
                error_type=type(exc).__name__,
                usage_unknown=attempted
                and not (
                    response is not None
                    and (
                        getattr(response, "usage_metadata", None)
                        or (getattr(response, "response_metadata", None) or {}).get(
                            "token_usage"
                        )
                    )
                ),
            )
            if (
                fallback_llm is not None
                and prompt
                and _is_transient_provider_error(exc)
            ):
                fb_model = model_name_of(fallback_llm)
                fb_usage: LLMUsage = {
                    **_zero_usage(fb_model, "generate"),
                    "n_passages": len(passages),
                }
                usages.append(fb_usage)
                fb_response = None
                try:
                    logger.warning(
                        "generate.fallback_attempt",
                        primary_model=model,
                        fallback_model=fb_model,
                        error_type=type(exc).__name__,
                    )
                    fb_response, populated, fb_elapsed = _invoke_once(
                        fallback_llm, fb_model, prompt, len(passages)
                    )
                    fb_usage.update(populated)
                    if fb_usage["finish_reason"] in ("length", "MAX_TOKENS"):
                        raise GenerationTruncatedError("Fallback output truncated")
                    fb_answer = extract_text(fb_response.content).strip()
                    if not fb_answer:
                        raise ValueError("Empty fallback generation response")
                    logger.info(
                        "generate.fallback_succeeded",
                        fallback_model=fb_model,
                        llm_s=round(fb_elapsed, 3),
                        completion_tokens=fb_usage["completion_tokens"],
                    )
                    return fb_answer, usages
                except Exception as fb_exc:
                    logger.warning(
                        "generate.fallback_failed",
                        fallback_model=fb_model,
                        error_type=type(fb_exc).__name__,
                    )
                    fb_usage.update(
                        generation_failed=True,
                        error_type=type(fb_exc).__name__,
                        usage_unknown=not (
                            fb_response is not None
                            and (
                                getattr(fb_response, "usage_metadata", None)
                                or (
                                    getattr(fb_response, "response_metadata", None)
                                    or {}
                                ).get("token_usage")
                            )
                        ),
                    )
            return (
                "Не удалось сформировать ответ из-за технического сбоя. "
                "Пожалуйста, повторите запрос позже.",
                usages if len(usages) > 1 else usage,
            )

    return _generate


_DEFAULT_RERANK = object()
_AUTO_CATALOG = object()


def _try_load_prebuilt_bm25(
    vector_store,
    *,
    filename: str,
    collection_name: str,
    persist_dir: str | None = None,
) -> BM25Index | None:
    """Load prebuilt gzip-JSON BM25 index from snapshot dir when doc counts match."""
    import os

    root = persist_dir or getattr(vector_store, "_persist_path", None)
    if not isinstance(root, str) or not os.path.isdir(root):
        return None
    artifact = os.path.join(root, filename)
    if not os.path.isfile(artifact):
        return None
    expected_count: int | None = None
    try:
        if hasattr(vector_store, "count"):
            expected_count = int(vector_store.count())
        elif hasattr(vector_store, "_collection"):
            expected_count = int(vector_store._collection.count())
    except Exception:
        expected_count = None
    t0 = time.perf_counter()
    loaded = load_prebuilt_bm25(
        artifact,
        expected_collection=collection_name,
        expected_doc_count=expected_count,
    )
    if loaded is not None:
        logger.info(
            "bm25.prebuilt_loaded",
            collection=collection_name,
            doc_count=expected_count,
            elapsed_s=round(time.perf_counter() - t0, 3),
        )
    return loaded


def _auto_load_catalog_backend(vector_store):
    """Load the sibling ``catalogs`` Chroma collection if present in the same snapshot."""
    import os

    from src.backends.chroma_backend import ChromaBackend
    from src.indexing.vector_store import load_optional_catalog_store

    if not isinstance(vector_store, ChromaBackend):
        return None
    persist_dir = getattr(vector_store, "_persist_path", None)
    if not isinstance(persist_dir, str) or not os.path.isdir(persist_dir):
        return None
    raw_vs = getattr(vector_store, "_vs", None)
    embeddings = getattr(raw_vs, "_embedding_function", None)
    cat_vs = load_optional_catalog_store(path=persist_dir, embeddings=embeddings)
    if cat_vs is None:
        return None
    backend = ChromaBackend(store=cat_vs)
    backend._persist_path = persist_dir
    return backend


def make_catalog_search_fn(
    catalog_store,
    catalog_bm25: BM25Index | None = None,
) -> Callable[..., List[dict]]:
    """Build a bounded hybrid retriever (vector + BM25 → RRF) over the catalogs store.

    Only executes when ``match_catalog_sources`` detects catalog intent in the query,
    preserving zero overhead and zero crowding on ordinary normative questions.
    """
    from config.settings import settings

    vec_fn = make_vector_search_fn(catalog_store)
    if catalog_bm25 is None:
        catalog_bm25 = _try_load_prebuilt_bm25(
            catalog_store,
            filename=BM25_CATALOGS_PREBUILT_FILENAME,
            collection_name=settings.CHROMA_CATALOG_COLLECTION_NAME,
        )
    if catalog_bm25 is None:
        if isinstance(catalog_store, VectorStoreBackend):
            corpus = list(catalog_store.iter_all_documents())
        else:
            data = catalog_store.get(include=["metadatas", "documents"])
            corpus = [
                {"text": text, "metadata": meta or {}}
                for text, meta in zip(data["documents"], data["metadatas"])
            ]
        catalog_bm25 = BM25Index(corpus) if corpus else None
    lex_fn = catalog_bm25.search if catalog_bm25 is not None else empty_search

    def _catalog_search(
        query: str,
        active_query: str | None = None,
        filters: dict | None = None,
        top_k: int | None = None,
    ) -> List[dict]:
        matched = match_catalog_sources(query)
        if active_query and active_query != query:
            for src in match_catalog_sources(active_query):
                if src not in matched:
                    matched.append(src)
        if not matched:
            return []

        limit = top_k if top_k is not None else v7_config.CATALOG_TOP_K
        if limit <= 0:
            return []

        cat_filters = dict(filters or {})
        cat_filters["source"] = matched[0] if len(matched) == 1 else {"$in": matched}
        fetch_k = max(limit * 3, 12)
        search_q = query or active_query or ""
        v_res = vec_fn(query=search_q, filters=cat_filters, top_k=fetch_k)
        b_res = lex_fn(query=search_q, filters=cat_filters, top_k=fetch_k)
        merged = rrf_merge(v_res, b_res, top_k=limit)
        if not merged:
            merged = sorted(v_res, key=lambda x: x.get("score", 0.0), reverse=True)[
                :limit
            ]

        out: List[dict] = []
        for p in merged[:limit]:
            meta = dict(p.get("metadata") or {})
            meta["corpus_role"] = "catalog"
            out.append({**p, "metadata": meta, "catalog": True})
        logger.info(
            "catalog_search.matched",
            sources=matched,
            returned=len(out),
        )
        return out

    return _catalog_search


def build_v7_runtime(
    vector_store,
    *,
    bm25_index: BM25Index | None = None,
    catalog_store=_AUTO_CATALOG,
    catalog_bm25: BM25Index | None = None,
    rerank=_DEFAULT_RERANK,
    expand=None,
    visual_proof=None,
    generate_simple=None,
    generate_complex=None,
    pack_limits=None,
) -> V7Runtime:
    """Bind an existing store and snapshot without initializing any LLM clients.

    Reuse this runtime (or pass the same BM25Index) for both corpus branches.
    Generation, expansion and visual callbacks are opt-in for Generic callers.
    """
    from config.settings import settings

    if bm25_index is None:
        bm25_index = _try_load_prebuilt_bm25(
            vector_store,
            filename=BM25_PREBUILT_FILENAME,
            collection_name=settings.CHROMA_COLLECTION_NAME,
        )
    if bm25_index is None:
        if isinstance(vector_store, VectorStoreBackend):
            corpus = list(vector_store.iter_all_documents())
        else:
            data = vector_store.get(include=["metadatas", "documents"])
            corpus = [
                {"text": text, "metadata": meta or {}}
                for text, meta in zip(data["documents"], data["metadatas"])
            ]
        bm25_index = BM25Index(corpus) if corpus else None
    lexical = bm25_index.search if bm25_index is not None else empty_search
    if rerank is _DEFAULT_RERANK:
        if settings.RERANKER_BACKEND.lower() == "crossencoder":
            rerank = make_crossencoder_rerank_fn(settings.CROSSENCODER_MODEL)
        else:
            rerank = make_rerank_fn(
                settings.RERANKING_MODEL, settings.FLASHRANK_CACHE_DIR
            )
    crossref = None
    if isinstance(vector_store, VectorStoreBackend):

        def crossref(passages, query, filters=None):
            return expand_cross_references(
                passages,
                vector_store,
                query=query,
                filters=filters,
                bm25_fn=lexical,
            )

    resolved_catalog = (
        _auto_load_catalog_backend(vector_store)
        if catalog_store is _AUTO_CATALOG
        else catalog_store
    )
    catalog_search = (
        make_catalog_search_fn(resolved_catalog, catalog_bm25=catalog_bm25)
        if resolved_catalog is not None
        else None
    )

    return V7Runtime(
        vector_search=make_vector_search_fn(vector_store),
        bm25_search=lexical,
        catalog_search=catalog_search,
        section_fetch=make_section_fetch_fn(vector_store),
        crossref_expander=crossref,
        rerank=rerank,
        expand=expand,
        visual_proof=visual_proof,
        generate_simple=generate_simple,
        generate_complex=generate_complex,
        pack_limits=pack_limits,
    )


def build_full_v7_runtime(
    vector_store,
    llm_provider: str | None = "gemini",
    *,
    enable_visual_proof: bool | None = None,
    strict_llm: bool = False,
) -> V7Runtime:
    """Bound runtime with generation wired in — the Generic (not retrieval-only)
    assembly. Mirrors init_v7_pipeline's LLM/rerank/visual-proof construction
    without mutating any node module's globals.

    When ``strict_llm=True`` (public deployments), primary LLM initialization
    errors raise instead of silently degrading to ``_stub_generate``.
    """
    generate_simple = None
    generate_complex = None
    expand = None
    if llm_provider:
        try:
            # Split generators: cheap model for the simple path, full-quality
            # model for the complex path (answer quality dominates CPS savings).
            generator_llm_complex = get_complex_llm(thinking_budget=4096)
            generator_llm_simple = get_simple_llm(thinking_budget=4096)
            fallback_llm = None
            try:
                fallback_llm = get_fallback_llm(thinking_budget=0)
            except Exception as fb_exc:
                logger.warning(
                    "Failed to initialize optional fallback LLM: %s. Proceeding without fallback.",
                    fb_exc,
                )
            xref_backend = (
                vector_store if isinstance(vector_store, VectorStoreBackend) else None
            )
            generate_simple = make_generate_fn(
                generator_llm_simple, backend=xref_backend, fallback_llm=fallback_llm
            )
            generate_complex = make_generate_fn(
                generator_llm_complex, backend=xref_backend, fallback_llm=fallback_llm
            )

            expander_llm = get_simple_llm(thinking_budget=0)
            expand = make_expand_fn(expander_llm)

            logger.info(
                "v7 LLM generator and expander built successfully",
                fallback_enabled=fallback_llm is not None,
            )
        except Exception as exc:
            if strict_llm:
                raise
            logger.warning(
                "Failed to initialize LLM for v7 generator: %s. "
                "Using rule-based stubs.",
                exc,
            )

    use_visual_proof = (
        v7_config.ENABLE_VISUAL_PROOF
        if enable_visual_proof is None
        else enable_visual_proof
    )
    visual_proof = None
    if use_visual_proof:
        try:
            visual_proof = make_visual_proof_fn()
            if visual_proof is not None:
                logger.info("v7 visual proof built successfully")
        except Exception as exc:
            logger.warning("Failed to initialize visual proof for v7: %s.", exc)
    else:
        logger.info("v7 visual proof disabled by configuration")

    return build_v7_runtime(
        vector_store,
        visual_proof=visual_proof,
        generate_simple=generate_simple,
        generate_complex=generate_complex,
        expand=expand,
    )


def warmup_runtime(runtime: V7Runtime) -> dict[str, float]:
    """Preload heavy caches (parent_context, domain centroids, reranker) at startup.

    Intended for FastAPI lifespan before /health/ready returns 200 so the first
    live user request does not absorb cold-load latency.
    """
    timings: dict[str, float] = {}

    if v7_config.PARENT_CONTEXT_ENABLE:
        t0 = time.perf_counter()
        try:
            from src.indexing.parent_context import _identity, _load_sidecar

            loaded = _load_sidecar(_identity(v7_config.PARENT_SIDECAR_PATH))
            timings["parent_context_s"] = round(time.perf_counter() - t0, 3)
            if loaded.sidecar is None:
                logger.warning(
                    "warmup.parent_context_unavailable", reason=loaded.reason
                )
        except Exception as exc:
            logger.warning("warmup.parent_context_failed", error=str(exc))

    if v7_config.DOMAIN_GATE_THRESHOLD > 0.0:
        t0 = time.perf_counter()
        try:
            from src.v7.domain_gate import get_corpus_centroid

            get_corpus_centroid()
            timings["domain_centroid_s"] = round(time.perf_counter() - t0, 3)
        except Exception as exc:
            logger.warning("warmup.domain_centroid_failed", error=str(exc))

    if runtime.rerank is not None:
        t0 = time.perf_counter()
        try:
            runtime.rerank("прогрев модели", [{"text": "прогрев модели"}], 1)
            timings["reranker_s"] = round(time.perf_counter() - t0, 3)
        except Exception as exc:
            logger.warning("warmup.reranker_failed", error=str(exc))

    logger.info("runtime.warmup_complete", **timings)
    return timings


def init_v7_pipeline(vector_store, llm_provider: str | None = "gemini") -> V7Runtime:
    """Initialize V7 pipeline from a vector store (raw Chroma or VectorStoreBackend).

    1. Creates vector search wrapper
    2. Injects it into rag_simple and rag_complex nodes
    3. Builds BM25 index from full corpus
    4. Injects FlashRank reranker into rag_complex
    5. Injects LLM-backed generate and expand functions (if provider available)

    Return the atomically captured runtime for build_graph(runtime=...).
    The legacy init(); build_graph() pair cannot guarantee which store wins
    if another initializer runs between those two calls.
    """
    from config.settings import settings

    # Serialize concurrent initialization: the 7 set_*_fn injectors + BM25 build
    # are not individually atomic, so a reader could observe a half-initialized
    # pipeline without this lock.
    with _init_lock:
        search_fn = make_vector_search_fn(vector_store)
        rag_simple_mod.set_vector_search(search_fn)
        rag_complex_mod.set_vector_search(search_fn)

        resolved_catalog = _auto_load_catalog_backend(vector_store)
        rag_simple_mod.set_catalog_search(
            make_catalog_search_fn(resolved_catalog)
            if resolved_catalog is not None
            else None
        )

        # Build BM25 corpus (prefer prebuilt gzip-JSON artifact when available).
        prebuilt_bm25 = _try_load_prebuilt_bm25(
            vector_store,
            filename=BM25_PREBUILT_FILENAME,
            collection_name=settings.CHROMA_COLLECTION_NAME,
        )
        if prebuilt_bm25 is not None:
            init_bm25_index(prebuilt_index=prebuilt_bm25)
        else:
            if isinstance(vector_store, VectorStoreBackend):
                corpus = list(vector_store.iter_all_documents())
            else:
                all_data = vector_store.get(include=["metadatas", "documents"])
                corpus = [
                    {"text": doc, "metadata": meta}
                    for doc, meta in zip(all_data["documents"], all_data["metadatas"])
                ]
            init_bm25_index(corpus)
        from src.v7 import nlp_core

        bound_bm25 = nlp_core._bm25_index
        lexical = bound_bm25.search if bound_bm25 is not None else empty_search

        # Inject section-aware expander for complex path
        try:
            section_fetch_fn = make_section_fetch_fn(vector_store)
            rag_complex_mod.set_section_fetch_fn(section_fetch_fn)
            logger.info("v7 section-aware expander injected successfully")
        except Exception as exc:
            logger.warning("Failed to initialize section fetch for v7: %s.", exc)

        # Единственная точка инжекта expander: pack_context (спек §1).
        if isinstance(vector_store, VectorStoreBackend):
            pack_context_mod.set_crossref_expander(
                lambda passages, query, filters=None: expand_cross_references(
                    passages,
                    vector_store,
                    query=query,
                    filters=filters,
                    bm25_fn=lexical,
                )
            )
            logger.info("v7 pack_context crossref expander injected successfully")
        else:
            pack_context_mod.set_crossref_expander(None)
            logger.info(
                "v7 pack_context crossref expander skipped: raw store has no filter API"
            )

        # Inject reranker (FlashRank or CrossEncoder+sigmoid)
        try:
            backend = (settings.RERANKER_BACKEND or "flashrank").lower()
            if backend == "crossencoder":
                rerank_fn = make_crossencoder_rerank_fn(
                    model_name=settings.CROSSENCODER_MODEL,
                )
                logger.info(
                    "v7 CrossEncoder reranker injected (model=%s)",
                    settings.CROSSENCODER_MODEL,
                )
            else:
                rerank_fn = make_rerank_fn(
                    model_name=settings.RERANKING_MODEL,
                    cache_dir=settings.FLASHRANK_CACHE_DIR,
                )
                logger.info("v7 FlashRank reranker injected successfully")
            rag_complex_mod.set_rerank_fn(rerank_fn)
        except Exception as exc:
            logger.warning(
                "Failed to initialize reranker for v7: %s. Complex path will skip reranking.",
                exc,
            )

        # Inject LLM-backed generate and expand functions
        if llm_provider:
            try:
                # Split generators: cheap model for the simple path, full-quality
                # model for the complex path (answer quality dominates CPS savings).
                generator_llm_complex = get_complex_llm(thinking_budget=4096)
                generator_llm_simple = get_simple_llm(thinking_budget=4096)
                xref_backend = (
                    vector_store
                    if isinstance(vector_store, VectorStoreBackend)
                    else None
                )
                generate_answer_mod.set_generate_fns(
                    simple=make_generate_fn(generator_llm_simple, backend=xref_backend),
                    complex_=make_generate_fn(
                        generator_llm_complex, backend=xref_backend
                    ),
                )

                expander_llm = get_simple_llm(thinking_budget=0)
                rag_simple_mod.set_expand_fn(make_expand_fn(expander_llm))

                logger.info("v7 LLM generator and expander injected successfully")
            except Exception as exc:
                logger.warning(
                    "Failed to initialize LLM for v7 generator: %s. "
                    "Using rule-based stubs.",
                    exc,
                )

        # Inject visual proof function for visual_enrichment node
        if v7_config.ENABLE_VISUAL_PROOF:
            try:
                visual_proof_fn = make_visual_proof_fn()
                if visual_proof_fn is not None:
                    visual_enrichment_mod.set_visual_proof_fn(visual_proof_fn)
                    logger.info("v7 visual proof injected successfully")
            except Exception as exc:
                logger.warning("Failed to initialize visual proof for v7: %s.", exc)
        else:
            visual_enrichment_mod.set_visual_proof_fn(None)
            logger.info("v7 visual proof disabled by configuration")

        return capture_legacy_runtime()


# Backward-compat alias — remove after one release cycle.
init_v7_from_chroma = init_v7_pipeline
