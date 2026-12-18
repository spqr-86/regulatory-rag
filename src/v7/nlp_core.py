"""V7 RAG pipeline — NLP utilities.

Lemmatization, BM25 index, RRF merge, MMR select.

Libraries (per design 5.5 — no reinventing):
- pymorphy3: morphological analysis / lemmatization
- razdel: Russian tokenization
- rank_bm25: BM25Okapi implementation

Source spec: docs/feature/migration-v7 (lines 350-779).
"""

from __future__ import annotations

# ANCHOR: BM25 owns a detached corpus snapshot and returns independent passages.
# Supports offline gzip-JSON prebuilt artifacts (no pickle) to avoid startup
# pymorphy3 lemmatization. Only shared morphological parsing is serialized.
import copy
import gzip
import json
import logging
import re
import threading
from collections import Counter
from pathlib import Path
from typing import List, Optional

import pymorphy3
from rank_bm25 import BM25Okapi
from razdel import tokenize as razdel_tokenize

from src.v7.config import v7_config
from src.v7.scope_filter import matches_filter

_logger = logging.getLogger(__name__)

BM25_PREBUILT_SCHEMA = 1
BM25_PREBUILT_FILENAME = "bm25_prebuilt.json.gz"
BM25_CATALOGS_PREBUILT_FILENAME = "bm25_catalogs_prebuilt.json.gz"

# ─── Singleton morph analyzer ──────────────────────────────────────────────

_morph = pymorphy3.MorphAnalyzer()
_morph_lock = threading.Lock()


def _parse_word(word):
    with _morph_lock:
        return _morph.parse(word)


# ─── Stop words (frozenset for O(1) lookups) ──────────────────────────────

STOP_WORDS: frozenset[str] = frozenset(
    {
        "для",
        "при",
        "что",
        "как",
        "или",
        "это",
        "все",
        "его",
        "они",
        "она",
        "быть",
        "было",
        "будет",
        "также",
        "уже",
        "так",
        "если",
        "только",
        "может",
        "нет",
        "без",
        "над",
        "под",
        "между",
        "через",
        "после",
        "перед",
        "более",
        "менее",
        "очень",
        "который",
        "должен",
        "требование",
        "соответствие",
        "согласно",
        "мочь",
        # interrogative / modal words — not domain content
        "какой",
        "каковой",  # lemma of "какова", "каков", "каковы"
        "такой",  # lemma of "такое" (from "что такое X")
        "этот",
        "сколько",
        "когда",
        "где",
        "почему",
        "зачем",
        "можно",
        "нужно",
        "надо",
        "есть",
        "ли",
        # Geographical / attribution words — appear in ALL Russian regulatory docs,
        # provide no domain discriminating power (every standard says "РФ" / "Россия").
        "россия",
        "российский",  # lemma of "Российской", "Российская", etc.
        "федерация",
        "федеральный",
    }
)


# ─── extract_keywords ─────────────────────────────────────────────────────


def extract_keywords(text: str) -> set[str]:
    """Keywords for keyword overlap check.

    pymorphy3 lemmatisation + razdel tokenisation.
    Preserves regulatory document numbers (СП 1.13130, ГОСТ 12.1.004).
    """
    # Extract document numbers BEFORE lemmatisation.
    # Dotted numbers (СП 1.13130, ГОСТ 12.1.004-91) and bare order numbers
    # (приказ 2464, 29н) — the latter would otherwise be dropped as pure digits.
    doc_numbers = set(re.findall(r"\d+(?:\.\d+)+(?:-\d+)?", text))
    doc_numbers |= set(re.findall(r"\b\d{2,}[а-яё]?\b", text.lower()))

    lemmas: set[str] = set()
    for token in razdel_tokenize(text):
        word = token.text.lower()
        if len(word) < 3 or not re.match(r"[а-яёa-z]", word):
            continue
        parsed = _parse_word(word)
        lemma = parsed[0].normal_form if parsed else word
        if lemma not in STOP_WORDS:
            lemmas.add(lemma)

    return lemmas | doc_numbers


# ─── compute_keyword_overlap ──────────────────────────────────────────────


def compute_keyword_overlap(query: str, passages: List[dict]) -> float:
    """Fraction of query keywords found in passages (0.0–1.0)."""
    query_kw = extract_keywords(query)
    if not query_kw:
        return 1.0
    passage_text = " ".join(p.get("text", "") for p in passages)
    passage_kw = extract_keywords(passage_text)
    return len(query_kw & passage_kw) / len(query_kw)


# ─── compute_doc_diversity ────────────────────────────────────────────────


def compute_doc_diversity(passages: List[dict]) -> tuple[int, float]:
    """(unique_doc_count, max_single_doc_ratio)."""
    if not passages:
        return 0, 1.0
    doc_ids = [p.get("doc_id", "unknown") for p in passages]
    counts = Counter(doc_ids)
    return len(counts), counts.most_common(1)[0][1] / len(passages)


# ─── BM25 ─────────────────────────────────────────────────────────────────


_NUMERAL_TO_DIGIT: dict[str, str] = {
    "один": "1",
    "два": "2",
    "три": "3",
    "четыре": "4",
    "пять": "5",
    "шесть": "6",
    "семь": "7",
    "восемь": "8",
    "девять": "9",
    "десять": "10",
}
_ALPHANUMERIC_REF_RE = re.compile(r"^(\d+)[а-яёa-z]{1,2}$")


def _lemmatize_for_bm25(text: str) -> List[str]:
    """Tokenise and lemmatise for BM25 index and queries."""
    tokens = []
    for token in razdel_tokenize(text):
        word = token.text.lower()
        if (len(word) < 2 and not word.isdigit()) or not re.match(
            r"[а-яёa-z0-9]", word
        ):
            continue
        parsed = _parse_word(word)
        lemma = parsed[0].normal_form if parsed else word
        lemma = _NUMERAL_TO_DIGIT.get(lemma, lemma)
        tokens.append(lemma)
        if m := _ALPHANUMERIC_REF_RE.match(word):
            tokens.append(m.group(1))
    return tokens


class BM25Index:
    """BM25 index over rank_bm25.BM25Okapi with pymorphy3 lemmatisation.

    Usage:
        index = BM25Index(passages)  # build once
        results = index.search(query, top_k=12)
    """

    def __init__(
        self,
        passages: List[dict],
        *,
        tokenized_corpus: List[List[str]] | None = None,
    ) -> None:
        self._passages = copy.deepcopy(passages)
        if tokenized_corpus is not None:
            if len(tokenized_corpus) != len(self._passages):
                raise ValueError("tokenized_corpus length must match passages length")
            corpus = tokenized_corpus
        else:
            corpus = [_lemmatize_for_bm25(p.get("text", "")) for p in self._passages]
        self._bm25 = BM25Okapi(corpus)

    @classmethod
    def from_prebuilt(
        cls, passages: List[dict], tokenized_corpus: List[List[str]]
    ) -> "BM25Index":
        """Construct BM25Index directly from pre-lemmatized tokens (fast startup)."""
        return cls(passages, tokenized_corpus=tokenized_corpus)

    def search(
        self,
        query: str,
        top_k: int = 12,
        filters: Optional[dict] = None,
    ) -> List[dict]:
        tokens = _lemmatize_for_bm25(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)

        candidates = []
        for i, score in enumerate(scores):
            p = self._passages[i]
            if filters and not matches_filter(p.get("metadata") or {}, filters):
                continue
            candidates.append((i, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in candidates[:top_k]:
            p = copy.deepcopy(self._passages[idx])
            s = float(score)
            p["bm25_score"] = round(s, 4)
            # Squash raw BM25 score into [0, 1] for the display/label field.
            # Uses a monotone sigmoid-like transform: s / (s + 5.0).
            # bm25_score retains the raw value for diagnostics.
            p["score"] = round(s / (s + 5.0), 4)
            # doc_id for diversity / MMR
            if "doc_id" not in p:
                p["doc_id"] = (p.get("metadata") or {}).get("source", "unknown")
            # Lift chunk_id from metadata to top level so RRF fusion / dedup
            # key on document identity (see passage_identity).
            if "chunk_id" not in p:
                meta_cid = (p.get("metadata") or {}).get("chunk_id")
                if meta_cid is not None:
                    p["chunk_id"] = meta_cid
            results.append(p)
        return results


def save_prebuilt_bm25(
    passages: List[dict],
    path: str | Path,
    *,
    collection: str = "documents",
) -> dict:
    """Lemmatize passages offline and persist as gzip-compressed JSON (no pickle)."""
    target = Path(path)
    tokenized = [_lemmatize_for_bm25(p.get("text", "")) for p in passages]
    payload = {
        "schema_version": BM25_PREBUILT_SCHEMA,
        "collection": collection,
        "doc_count": len(passages),
        "passages": passages,
        "tokenized_corpus": tokenized,
    }
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as fh:
        json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
    tmp_path.replace(target)
    return {
        "path": str(target),
        "collection": collection,
        "doc_count": len(passages),
        "bytes": target.stat().st_size,
    }


def load_prebuilt_bm25(
    path: str | Path,
    *,
    expected_collection: str | None = None,
    expected_doc_count: int | None = None,
) -> Optional[BM25Index]:
    """Load prebuilt gzip-JSON BM25 index if present and matching snapshot invariants."""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        with gzip.open(target, "rt", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, dict):
            raise ValueError("prebuilt BM25 payload must be a JSON object")
        if payload.get("schema_version") != BM25_PREBUILT_SCHEMA:
            raise ValueError(
                f"unsupported prebuilt BM25 schema_version={payload.get('schema_version')!r}"
            )
        if (
            expected_collection is not None
            and payload.get("collection") != expected_collection
        ):
            raise ValueError(
                f"prebuilt BM25 collection={payload.get('collection')!r} != {expected_collection!r}"
            )
        passages = payload.get("passages")
        tokenized = payload.get("tokenized_corpus")
        if not isinstance(passages, list) or not isinstance(tokenized, list):
            raise ValueError("prebuilt BM25 missing passages or tokenized_corpus")
        if expected_doc_count is not None and len(passages) != expected_doc_count:
            raise ValueError(
                f"prebuilt BM25 doc_count={len(passages)} != expected {expected_doc_count}"
            )
        return BM25Index.from_prebuilt(passages, tokenized)
    except Exception as exc:
        _logger.warning("Failed to load prebuilt BM25 from %s: %s", target, exc)
        return None


# ─── Global BM25 index ───────────────────────────────────────────────────

_bm25_index: Optional[BM25Index] = None


def init_bm25_index(
    passages: List[dict] | None = None,
    *,
    prebuilt_index: Optional[BM25Index] = None,
    prebuilt_path: str | Path | None = None,
    expected_collection: str | None = None,
    expected_doc_count: int | None = None,
) -> None:
    """Initialize global BM25 index from a prebuilt artifact or raw passages."""
    global _bm25_index
    if prebuilt_index is not None:
        _bm25_index = prebuilt_index
        return
    if prebuilt_path is not None:
        loaded = load_prebuilt_bm25(
            prebuilt_path,
            expected_collection=expected_collection,
            expected_doc_count=expected_doc_count,
        )
        if loaded is not None:
            _bm25_index = loaded
            return
    _bm25_index = BM25Index(passages or [])


def bm25_search(
    query: str,
    filters: Optional[dict] = None,
    top_k: int = 12,
) -> List[dict]:
    """BM25 full-text search with pymorphy3 lemmatisation.

    Requires prior init_bm25_index() with corpus.
    """
    if _bm25_index is not None:
        return _bm25_index.search(query, top_k, filters)
    return []


# ─── Document identity ────────────────────────────────────────────────────


def passage_identity(p: dict) -> str:
    """Stable document-identity key for fusion / dedup.

    Prefers the index-time ``chunk_id`` (per-source sequential int). When it is
    absent (e.g. an old index not yet reindexed) falls back to a STABLE content
    hash ``source|page_no|text[:80]`` — never the rank/list position, so two
    copies of the same chunk from vector + BM25 lists collapse to one and two
    distinct chunks at the same rank do NOT collide.
    """
    cid = p.get("chunk_id")
    if cid is not None and cid != "":
        meta = p.get("metadata") or {}
        source = meta.get("source", "")
        return f"{source}#{cid}"
    meta = p.get("metadata") or {}
    source = meta.get("source", "")
    page_no = meta.get("page_no", "")
    text = (p.get("text", "") or "")[:80]
    return f"{source}|{page_no}|{text}"


# ─── RRF merge ────────────────────────────────────────────────────────────


def rrf_merge(
    *result_lists: List[dict],
    top_k: int = 12,
    k: int | None = None,
) -> List[dict]:
    """Reciprocal Rank Fusion — merges results from multiple retrievers.

    RRF score = Σ 1 / (k + rank_i) across all lists.
    k=60 — standard value (Cormack et al.).
    Dedup by chunk_id.
    """
    if k is None:
        k = v7_config.RRF_K

    chunk_scores: dict[str, float] = {}
    chunk_map: dict[str, dict] = {}

    for results in result_lists:
        for rank, p in enumerate(results):
            cid = passage_identity(p)
            rrf_score = 1.0 / (k + rank + 1)
            chunk_scores[cid] = chunk_scores.get(cid, 0.0) + rrf_score
            if cid not in chunk_map:
                chunk_map[cid] = p

    ranked = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    result = []
    for cid, score in ranked:
        p = dict(chunk_map[cid])
        p["rrf_score"] = round(score, 5)
        result.append(p)

    return result


# ─── MMR select ───────────────────────────────────────────────────────────


def mmr_select(
    passages: List[dict],
    top_k: int,
    lambda_param: float | None = None,
) -> List[dict]:
    """Maximal Marginal Relevance over already retrieved passages.

    Used by evaluate_complex to fill the merged candidate from the complex
    pool. Relevance is rerank_score, then vector_score, then score; the
    diversity penalty is based on doc_id.
    """
    if lambda_param is None:
        lambda_param = v7_config.MMR_LAMBDA

    if len(passages) <= top_k:
        return passages

    selected: List[dict] = []
    remaining = list(passages)
    selected_doc_ids: Counter = Counter()

    for _ in range(top_k):
        best_idx = -1
        best_mmr = -1.0

        for i, p in enumerate(remaining):
            # A rerank score rounded to 0.0 is a score, not a missing value.
            relevance = p.get("rerank_score")
            if relevance is None:
                relevance = p.get("vector_score") or p.get("score", 0.0)
            doc_id = p.get("doc_id", "unknown")
            doc_count = selected_doc_ids.get(doc_id, 0)
            diversity_penalty = doc_count / max(len(selected), 1)
            mmr_score = (
                lambda_param * relevance - (1 - lambda_param) * diversity_penalty
            )

            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = i

        if best_idx < 0:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        selected_doc_ids[chosen.get("doc_id", "unknown")] += 1

    return selected
