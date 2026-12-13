"""Cross-reference expansion for v7 passages.

Pure passage logic (no LLM-factory deps). Extracted from bridge.py.

Given the retrieved passages, pulls in chunks linked via in-text references
(пункт N, статья N), numbered-list siblings, same-bbox continuations, and a
BM25 re-search within the same sources. All per-source backend fetches are
cached for the duration of one call so each source is scanned at most once.
"""

from __future__ import annotations

# ANCHOR: all source fetches and lexical lookups use this call's bound corpus.
# Legacy callers may omit bm25_fn; graph runtime factories always supply it.
import re
import time

import structlog

from src.v7.nlp_core import bm25_search, extract_keywords
from src.v7.scope_filter import matches_filter

logger = structlog.get_logger()

# Patterns for Russian references to clauses/articles in regulations.
# Each pattern yields (kind, captured_value).
_REF_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("clause", re.compile(r"(?:пункт\w*|пп\.?)\s+(\d+(?:\.\d+)?)", re.IGNORECASE)),
    ("article", re.compile(r"стать\w+\s+(\d+(?:\.\d+)?)", re.IGNORECASE)),
    ("subpara", re.compile(r'(?:подпункт\w*|пп\.?)\s+[«"]([а-яё])[»"]', re.IGNORECASE)),
]

# Cross-document reference from subordinate orders (223н, 2464, 766н, 342н, ...) to ТК РФ.
_TK_SOURCE = "тк рф.pdf"
_TK_ARTICLE_REF_RE = re.compile(
    r"(?:стать\w+|\bст\.?)\s+(\d+(?:\.\d+)?)", re.IGNORECASE
)
_TK_EXPLICIT_RE = re.compile(r"\b(?:трудов\w+\s+кодекс\w*|тк\s*рф)\b", re.IGNORECASE)
_BARE_CODE_RE = re.compile(r"\bкодекс\w*\b", re.IGNORECASE)
_NON_TK_CODE_RE = re.compile(
    r"\b(?:настоящ\w*|уголовн\w*|гражданск\w*|налогов\w*|семейн\w*|жилищн\w*"
    r"|земельн\w*|градостроительн\w*|бюджетн\w*|воздушн\w*|водн\w*|лесн\w*"
    r"|административн\w*|ук\s*рф|гк\s*рф|нк\s*рф|коап)\b",
    re.IGNORECASE,
)

# A clause/article number followed within a few words by the name of another
# act ("статьи 213 Трудового кодекса", "пунктом 3 Федерального закона") points
# outside the current document. "настоящих Правил"/"настоящего Кодекса" keeps
# the ref internal. The tail stops at sentence punctuation.
_REF_TAIL_RE = re.compile(r"[^.;:()]{0,80}")
_OTHER_ACT_RE = re.compile(
    r"\b(?:(настоящ\w*)\s+)?"
    r"(?:кодекс\w*|закон(?:а|у|ом|е|ы|ов|ам|ами)?|постановлени\w*|приказ\w*)\b",
    re.IGNORECASE,
)
_REF_TAIL_WORDS = 6

# Subparagraph of a numbered list, e.g. "46. а) ..."
_SUBPARA_RE = re.compile(r"^\s*(\d+)\.\s+[а-яё]\)", re.IGNORECASE)

# Start of an appendix inside a multi-appendix document (e.g. "Приложение № 4 ...").
_APPENDIX_HEAD_RE = re.compile(r"^\s*Приложение(?:\s+(?:№|N)\s*\d+)?\b", re.IGNORECASE)

# Legal defined-term alias: "(далее - список лиц)", "(далее — объект защиты ...)".
_ALIAS_DEF_RE = re.compile(r"\(далее\s*[-–—]\s*([^)]{3,90})\)", re.IGNORECASE)
_ALIAS_ACT_STOP_RE = re.compile(
    r"\b(?:федеральн\w+\s+закон|приказ|постановлени|кодекс|"
    r"правил\w*\s+противопожар|настоящ|порядок|стандар|регламент|"
    r"методик|закон\s*(?:№|от\b)|требовани\w*\s+настоящ)\b",
    re.IGNORECASE,
)
_ALIAS_GENERIC_STOP_RE = re.compile(
    r"^(?:руководител\w+\s+организац\w*(?:\s+и\s+граждан\w*)?|"
    r"физическ\w+\s+лиц\w*|юридическ\w+\s+лиц\w*|объект\w*\s+защит\w*|"
    r"работодател\w*\s+и\s+работник\w*|принимающ\w+\s+сторон\w*|"
    r"обособленн\w+\s+подразделен\w*|письменн\w+\s+уведомлен\w*|"
    r"орган\w*\s+(?:государственн\w+\s+)?власт\w*)$",
    re.IGNORECASE,
)
_CLAUSE_START_RE = re.compile(r"^\s*\d+(?:\.\d+)?\.\s")
_ALIAS_FORWARD_WINDOW = 8

# Caps on how many chunks each mechanism may add.
_CAP_MECH1_PER_PASSAGE = 5
_CAP_MECH1_TOTAL = 15
_CAP_TK_PER_ARTICLE = 3
_CAP_TK_TOTAL = 6
_CAP_MECH3_TOTAL = 10
_CAP_MECH4_TOTAL = 10
_CAP_MECH5_TOTAL = 4
_CAP_MECH6_PER_PASSAGE = 2
_CAP_MECH6_TOTAL = 4


def _extract_defined_aliases(text: str) -> list[tuple[str, frozenset[str]]]:
    """Extract non-act, non-generic defined terms from '(далее - <term>)' clauses."""
    out: list[tuple[str, frozenset[str]]] = []
    seen: set[frozenset[str]] = set()
    for m in _ALIAS_DEF_RE.finditer(text or ""):
        raw = " ".join(m.group(1).strip().rstrip(".,;").split())
        if (
            not raw
            or _ALIAS_ACT_STOP_RE.search(raw)
            or _ALIAS_GENERIC_STOP_RE.match(raw)
        ):
            continue
        lemmas = frozenset(extract_keywords(raw))
        if len(lemmas) < 2 or lemmas in seen:
            continue
        seen.add(lemmas)
        out.append((raw, lemmas))
    return out


def _int_chunk_id(obj: dict) -> int | None:
    """Return non-negative integer chunk_id from a passage or metadata dict."""
    val = obj.get("chunk_id")
    if val is None and "metadata" in obj:
        val = (obj.get("metadata") or {}).get("chunk_id")
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, str) and val.isdigit():
        return int(val)
    return None


def _names_other_act(text: str, pos: int) -> bool:
    """True if the words right after a ref number name a different act."""
    tail = _REF_TAIL_RE.match(text, pos).group(0)
    tail = " ".join(tail.split()[:_REF_TAIL_WORDS])
    m = _OTHER_ACT_RE.search(tail)
    return bool(m) and not m.group(1)


def _extract_tk_refs(text: str, source: str = "") -> list[str]:
    """Extract ТК РФ article numbers referenced from non-ТК regulatory acts.

    Matches explicit "Трудового кодекса" / "ТК РФ" and bare "Кодекса" (used in
    labor-safety orders like 223н), while rejecting Criminal/Admin/Civil codes
    and intra-ТК self-references ("настоящего Кодекса").
    """
    if (source or "").lower() == _TK_SOURCE:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for m in _TK_ARTICLE_REF_RE.finditer(text):
        tail = _REF_TAIL_RE.match(text, m.end()).group(0)
        tail_words = " ".join(tail.split()[: _REF_TAIL_WORDS + 2])
        is_tk = bool(_TK_EXPLICIT_RE.search(tail_words))
        if not is_tk and _BARE_CODE_RE.search(tail_words):
            if not _NON_TK_CODE_RE.search(tail_words):
                is_tk = True
        if is_tk:
            art = m.group(1)
            if art not in seen:
                seen.add(art)
                found.append(art)
    return found


def _extract_refs(text: str) -> list[tuple[str, str]]:
    """Extract typed clause/article/subparagraph references from chunk text.

    Returns a list of (kind, value) tuples, e.g.:
      ("clause", "46"), ("article", "5"), ("subpara", "а")
    """
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for kind, pattern in _REF_PATTERNS:
        for m in pattern.finditer(text):
            if kind != "subpara" and _names_other_act(text, m.end()):
                continue
            ref = (kind, m.group(1))
            if ref not in seen:
                seen.add(ref)
                found.append(ref)
    return found


def _ref_matches_doc(
    kind: str, value: str, content: str, has_clause_context: bool
) -> bool:
    """Return True if (kind, value) structurally matches the document content.

    Uses regex-based structural matching to avoid false positives from bare
    substring search (e.g. "46" matching "2464", "146", years, sums).
    """
    v = re.escape(value)
    if kind == "clause":
        # Match "46. " at line start OR "пункт 46" as a phrase
        return bool(
            re.search(
                rf"(?m)(^\s*{v}\.(?=\s))|(\bпункт\w*\s+{v}\b)",
                content,
                re.IGNORECASE,
            )
        )
    if kind == "article":
        return bool(re.search(rf"\bстать\w+\s+{v}\b", content, re.IGNORECASE))
    if kind == "subpara":
        # Only match as a list marker "а)" at the start of a line AND only when
        # the passage already established a clause context (otherwise every Russian
        # chunk containing the letter would match).
        if not has_clause_context:
            return False
        return bool(re.search(rf"(?m)^\s*{v}\)", content, re.IGNORECASE))
    return False


def expand_cross_references(
    passages: list[dict],
    backend,
    query: str = "",
    filters: dict | None = None,
    *,
    bm25_fn=None,
) -> list[dict]:
    """Fetch chunks linked to the found passages via cross-references.

    Mechanisms:
    1. Explicit refs: searches for "пункт N", "статью N" in passage text and pulls
       chunks from the same source where that number appears (structural regex match).
    2. BM25 re-search: for each unique source in passages runs bm25_search
       on the query and adds chunks from that source (catches reverse references).
    3. Numbered-list expansion: sibling subparagraphs "N. б)", "N. в)" ...
    4. Same-bbox block expansion: siblings sharing source + page_no + bbox.

    Each source's docs are fetched ONCE per call and cached (mechanisms 1/3/4
    reuse the same scan), avoiding O(passages × refs) full-collection scans.
    """
    if not passages:
        return passages

    lexical_search = bm25_search if bm25_fn is None else bm25_fn

    existing_texts = {p["text"] for p in passages}
    extra: list[dict] = []

    # Per-call cache: source -> list[Document]. Fetch each source at most once.
    _source_docs_cache: dict[str, list] = {}

    def _get_source_docs(source: str) -> list:
        if source not in _source_docs_cache:
            try:
                fetched = backend.get_by_filter(
                    # Scope filter too: a same-named source must not bypass it.
                    where={**(filters or {}), "source": source},
                    limit=500,
                )
                _source_docs_cache[source] = [
                    doc
                    for doc in fetched
                    if matches_filter(dict(doc.metadata or {}), filters)
                ]
            except Exception as exc:
                logger.warning(
                    "cross_ref source fetch failed", source=source, error=str(exc)
                )
                _source_docs_cache[source] = []
        return _source_docs_cache[source]

    def _passage_from_doc(doc, score: float) -> dict:
        meta = dict(doc.metadata or {})
        passage = {
            "text": doc.page_content,
            "score": score,
            "metadata": meta,
            "cross_ref": True,
            "doc_id": meta.get("source", "unknown"),
        }
        if "chunk_id" in meta:
            passage["chunk_id"] = meta["chunk_id"]
        return passage

    def _add(doc, score: float = 0.35) -> None:
        if doc.page_content and doc.page_content not in existing_texts:
            existing_texts.add(doc.page_content)
            extra.append(_passage_from_doc(doc, score))

    t_start = time.perf_counter()

    def _is_catalog(p: dict) -> bool:
        return (p.get("metadata") or {}).get("corpus_role") in (
            "catalog",
            "catalog_summary",
        )

    core_passages = [p for p in passages if not _is_catalog(p)]

    def _appendix_segments(source: str) -> dict[int, int]:
        """Map chunk_id → appendix segment index (0 = main body, 1..N = appendices)."""
        docs = _get_source_docs(source)
        indexed: list[tuple[int, str]] = []
        for doc in docs:
            cid = _int_chunk_id(doc.metadata or {})
            if cid is not None:
                indexed.append((cid, doc.page_content or ""))
        indexed.sort(key=lambda pair: pair[0])
        seg = 0
        result: dict[int, int] = {}
        for cid, content in indexed:
            if _APPENDIX_HEAD_RE.match(content):
                seg += 1
            result[cid] = seg
        return result

    _appendix_seg_cache: dict[str, dict[int, int]] = {}

    def _get_appendix_segments(source: str) -> dict[int, int]:
        if source not in _appendix_seg_cache:
            _appendix_seg_cache[source] = _appendix_segments(source)
        return _appendix_seg_cache[source]

    # ── Mechanism 1: explicit refs in passage text ───────────────────────────
    mech1_total = 0
    for passage in core_passages:
        if mech1_total >= _CAP_MECH1_TOTAL:
            break
        source = passage.get("metadata", {}).get("source", "")
        if not source:
            continue
        refs = _extract_refs(passage.get("text", ""))
        if not refs:
            continue

        # Determine if the passage establishes a clause context (needed for
        # subpara matching — prevents bare letter "а" from matching everything).
        has_clause_context = any(kind == "clause" for kind, _ in refs)

        docs = _get_source_docs(source)
        passage_cid = _int_chunk_id(passage)
        seg_map = _get_appendix_segments(source) if passage_cid is not None else {}
        passage_seg = seg_map.get(passage_cid) if passage_cid is not None else None

        # Collect matches per ref so multi-appendix docs (e.g. 1120.md Прил. 1..4)
        # resolve "пункте 1" within the same appendix first instead of stealing
        # clause 1 from an earlier appendix.
        candidates: list = []
        seen_candidates: set[str] = set()
        for kind, value in refs:
            ref_matches = [
                doc
                for doc in docs
                if doc.page_content
                and doc.page_content not in existing_texts
                and doc.page_content not in seen_candidates
                and _ref_matches_doc(kind, value, doc.page_content, has_clause_context)
            ]
            if not ref_matches:
                continue
            if passage_cid is not None:
                if passage_seg is not None:
                    same_seg = [
                        doc
                        for doc in ref_matches
                        if seg_map.get(_int_chunk_id(doc.metadata or {})) == passage_seg
                    ]
                    if same_seg:
                        ref_matches = same_seg

                def _dist(doc) -> int:
                    dcid = _int_chunk_id(doc.metadata or {})
                    return abs(dcid - passage_cid) if dcid is not None else 10**9

                ref_matches.sort(key=_dist)
            for doc in ref_matches:
                if doc.page_content not in seen_candidates:
                    seen_candidates.add(doc.page_content)
                    candidates.append(doc)

        added_for_passage = 0
        for doc in candidates:
            if added_for_passage >= _CAP_MECH1_PER_PASSAGE:
                break
            if mech1_total >= _CAP_MECH1_TOTAL:
                break
            _add(doc)
            added_for_passage += 1
            mech1_total += 1

    t_mech1 = time.perf_counter() - t_start
    logger.debug("cross_ref.mech1_added", count=mech1_total)

    # ── Mechanism 1b: cross-document references from orders → ТК РФ ──────────
    tk_total = 0
    tk_articles_seen: set[str] = set()
    query_lemmas = extract_keywords(query) if query else set()
    for passage in core_passages:
        if tk_total >= _CAP_TK_TOTAL:
            break
        source = passage.get("metadata", {}).get("source", "")
        tk_arts = _extract_tk_refs(passage.get("text", ""), source=source)
        if not tk_arts:
            continue
        tk_docs = _get_source_docs(_TK_SOURCE)
        if not tk_docs:
            continue
        for art_num in tk_arts:
            if tk_total >= _CAP_TK_TOTAL:
                break
            if art_num in tk_articles_seen:
                continue
            tk_articles_seen.add(art_num)
            heading_re = re.compile(
                rf"(?mi)^\s*Статья\s+{re.escape(art_num)}(?:\.|\s|$)"
            )
            matched_docs = [
                doc
                for doc in tk_docs
                if (
                    str((doc.metadata or {}).get("article", "")) == art_num
                    or heading_re.search(doc.page_content or "")
                )
                and doc.page_content not in existing_texts
            ]
            if not matched_docs:
                continue
            if query_lemmas and len(matched_docs) > _CAP_TK_PER_ARTICLE:
                matched_docs.sort(
                    key=lambda d: len(
                        query_lemmas & extract_keywords(d.page_content or "")
                    ),
                    reverse=True,
                )
            for doc in matched_docs[:_CAP_TK_PER_ARTICLE]:
                if tk_total >= _CAP_TK_TOTAL:
                    break
                _add(doc)
                tk_total += 1
    if tk_total:
        logger.debug("cross_ref.mech1b_tk_added", count=tk_total)

    # ── Mechanism 2: BM25 re-search within same sources ───────────────────────
    mech2_total = 0
    if query:
        try:
            unique_sources = {
                p.get("metadata", {}).get("source", "") for p in core_passages
            } - {""}
            bm25_results = lexical_search(query, filters=filters, top_k=30)
            for r in bm25_results:
                if not matches_filter(r.get("metadata") or {}, filters):
                    continue
                if r.get("metadata", {}).get("source") in unique_sources:
                    text = r.get("text", "")
                    if text and text not in existing_texts:
                        existing_texts.add(text)
                        meta = r.get("metadata", {})
                        p = {
                            "text": text,
                            "score": 0.35,
                            "metadata": meta,
                            "cross_ref": True,
                        }
                        if r.get("chunk_id") is not None:
                            p["chunk_id"] = r["chunk_id"]
                        elif "chunk_id" in meta:
                            p["chunk_id"] = meta["chunk_id"]
                        extra.append(p)
                        mech2_total += 1
        except Exception as exc:
            logger.warning("cross_ref.bm25_research_failed", error=str(exc))

    t_mech2 = time.perf_counter() - t_start - t_mech1
    logger.debug("cross_ref.mech2_added", count=mech2_total)

    # ── Mechanism 3: numbered-list expansion ─────────────────────────────────
    # If a passage starts with "N. а)" (subparagraph of a numbered list), pull
    # sibling subparagraphs "N. б)", "N. в)" ... from the same source so the
    # full enumeration is available for generation.
    mech3_total = 0
    for passage in list(core_passages):  # iterate original non-catalog only
        if mech3_total >= _CAP_MECH3_TOTAL:
            break
        text = passage.get("text", "")
        m = _SUBPARA_RE.match(text)
        if not m:
            continue
        para_num = m.group(1)
        source = passage.get("metadata", {}).get("source", "")
        if not source:
            continue
        for doc in _get_source_docs(source):
            if mech3_total >= _CAP_MECH3_TOTAL:
                break
            if _SUBPARA_RE.match(doc.page_content) and doc.page_content.startswith(
                para_num + "."
            ):
                if doc.page_content not in existing_texts:
                    _add(doc)
                    mech3_total += 1

    t_mech3 = time.perf_counter() - t_start - t_mech1 - t_mech2
    logger.debug("cross_ref.mech3_added", count=mech3_total)

    # ── Mechanism 4: same-bbox block expansion ───────────────────────────────
    # HybridChunker sometimes splits one PDF text block into multiple chunks
    # that share the same source + page_no + bbox. Pull all siblings so a
    # truncated sentence ("связана с ...") gets its continuation.
    # Siblings inherit the parent passage score so they rank alongside it.
    bbox_extra: list[dict] = []
    mech4_total = 0

    def _add_bbox(doc, parent_score: float) -> None:
        nonlocal mech4_total
        if mech4_total >= _CAP_MECH4_TOTAL:
            return
        if doc.page_content and doc.page_content not in existing_texts:
            existing_texts.add(doc.page_content)
            bbox_extra.append(_passage_from_doc(doc, parent_score))
            mech4_total += 1

    for passage in list(core_passages):  # iterate original non-catalog only
        meta = passage.get("metadata", {})
        source = meta.get("source", "")
        page_no = meta.get("page_no")
        bbox = meta.get("bbox")
        if not (source and page_no is not None and bbox):
            continue
        parent_score = passage.get("score", 0.35)
        for doc in _get_source_docs(source):
            dm = doc.metadata or {}
            if (
                dm.get("page_no") == page_no
                and dm.get("bbox") == bbox
                and dm.get("source") == source
            ):
                _add_bbox(doc, parent_score)

    t_mech4 = time.perf_counter() - t_start - t_mech1 - t_mech2 - t_mech3

    # ── Mechanism 5: single-chunk gap-fill within same source ────────────────
    # If chunks k and k+2 from the same non-catalog source are already present
    # (e.g. clauses 4.1 and 5), pull the missing k+1 (clause 4.2) so caveats or
    # exceptions sandwiched between neighbours are not silently dropped.
    gap_extra: list[dict] = []
    mech5_total = 0
    ids_by_source: dict[str, set[int]] = {}
    for passage in [*core_passages, *bbox_extra, *extra]:
        if _is_catalog(passage):
            continue
        source = (passage.get("metadata") or {}).get("source", "")
        cid = _int_chunk_id(passage)
        if source and cid is not None:
            ids_by_source.setdefault(source, set()).add(cid)

    for source, present_ids in ids_by_source.items():
        if mech5_total >= _CAP_MECH5_TOTAL:
            break
        missing = [
            k + 1
            for k in sorted(present_ids)
            if (k + 2) in present_ids and (k + 1) not in present_ids
        ]
        if not missing:
            continue
        by_cid: dict[int, object] = {}
        for doc in _get_source_docs(source):
            dm = doc.metadata or {}
            if dm.get("corpus_role") == "catalog":
                continue
            dcid = _int_chunk_id(dm)
            if dcid is not None and dcid not in by_cid:
                by_cid[dcid] = doc
        for target_cid in missing:
            if mech5_total >= _CAP_MECH5_TOTAL:
                break
            doc = by_cid.get(target_cid)
            if (
                doc is not None
                and doc.page_content
                and doc.page_content not in existing_texts
            ):
                existing_texts.add(doc.page_content)
                gap_extra.append(_passage_from_doc(doc, 0.35))
                mech5_total += 1

    t_mech5 = time.perf_counter() - t_start - t_mech1 - t_mech2 - t_mech3 - t_mech4

    # ── Mechanism 6: defined-term / legal alias linking "(далее - <term>)" ───
    # 6a (forward): a retrieved clause defines "(далее - список лиц)" and the
    #     immediately following clause starts "10. В списке лиц указываются:"
    #     without repeating the full query terms.
    # 6b (backward): a retrieved clause uses a multi-word defined term
    #     ("объект защиты с массовым пребыванием людей") defined earlier in the
    #     same source via "(далее - ...)".
    alias_extra: list[dict] = []
    mech6_total = 0
    _source_aliases_cache: dict[
        str, list[tuple[frozenset[str], object, int | None]]
    ] = {}

    def _get_source_aliases(
        source: str,
    ) -> list[tuple[frozenset[str], object, int | None]]:
        if source not in _source_aliases_cache:
            entries: list[tuple[frozenset[str], object, int | None]] = []
            seen_lemmas: set[frozenset[str]] = set()
            docs_sorted = sorted(
                _get_source_docs(source),
                key=lambda d: (
                    _int_chunk_id(d.metadata or {})
                    if _int_chunk_id(d.metadata or {}) is not None
                    else 10**9
                ),
            )
            for doc in docs_sorted:
                if (doc.metadata or {}).get("corpus_role") == "catalog":
                    continue
                dcid = _int_chunk_id(doc.metadata or {})
                for _, lemmas in _extract_defined_aliases(doc.page_content or ""):
                    if len(lemmas) >= 3 and lemmas not in seen_lemmas:
                        seen_lemmas.add(lemmas)
                        entries.append((lemmas, doc, dcid))
            _source_aliases_cache[source] = entries
        return _source_aliases_cache[source]

    def _add_alias(doc) -> bool:
        nonlocal mech6_total
        if mech6_total >= _CAP_MECH6_TOTAL:
            return False
        if doc.page_content and doc.page_content not in existing_texts:
            existing_texts.add(doc.page_content)
            alias_extra.append(_passage_from_doc(doc, 0.35))
            mech6_total += 1
            return True
        return False

    for passage in core_passages:
        if mech6_total >= _CAP_MECH6_TOTAL:
            break
        source = (passage.get("metadata") or {}).get("source", "")
        if not source:
            continue
        p_text = passage.get("text", "")
        p_cid = _int_chunk_id(passage)
        added_here = 0

        # 6a: forward — definition → first following clause using that alias
        defined = _extract_defined_aliases(p_text)
        if defined and p_cid is not None:
            nearby = sorted(
                (
                    (dcid, doc)
                    for doc in _get_source_docs(source)
                    if (doc.metadata or {}).get("corpus_role") != "catalog"
                    and (dcid := _int_chunk_id(doc.metadata or {})) is not None
                    and p_cid < dcid <= p_cid + _ALIAS_FORWARD_WINDOW
                ),
                key=lambda pair: pair[0],
            )
            for _, lemmas in defined:
                if (
                    added_here >= _CAP_MECH6_PER_PASSAGE
                    or mech6_total >= _CAP_MECH6_TOTAL
                ):
                    break
                for _, doc in nearby:
                    content = doc.page_content or ""
                    if content in existing_texts or not _CLAUSE_START_RE.match(content):
                        continue
                    if lemmas <= extract_keywords(content):
                        if _add_alias(doc):
                            added_here += 1
                        break

        # 6b: backward — usage of a >=3-lemma defined term → defining chunk
        if added_here < _CAP_MECH6_PER_PASSAGE and mech6_total < _CAP_MECH6_TOTAL:
            src_aliases = _get_source_aliases(source)
            if src_aliases:
                p_lemmas = extract_keywords(p_text)
                seg_map = _get_appendix_segments(source) if p_cid is not None else {}
                p_seg = seg_map.get(p_cid) if p_cid is not None else None
                for lemmas, def_doc, def_cid in src_aliases:
                    if (
                        added_here >= _CAP_MECH6_PER_PASSAGE
                        or mech6_total >= _CAP_MECH6_TOTAL
                    ):
                        break
                    if (
                        def_doc.page_content == p_text
                        or def_doc.page_content in existing_texts
                    ):
                        continue
                    if p_seg is not None and def_cid is not None:
                        def_seg = seg_map.get(def_cid)
                        if def_seg not in (None, 0, p_seg):
                            continue
                    if lemmas <= p_lemmas:
                        if _add_alias(def_doc):
                            added_here += 1

    t_mech6 = (
        time.perf_counter() - t_start - t_mech1 - t_mech2 - t_mech3 - t_mech4 - t_mech5
    )
    t_total = time.perf_counter() - t_start
    logger.info(
        "cross_ref.timing",
        total_s=round(t_total, 3),
        mech1_s=round(t_mech1, 3),
        mech2_s=round(t_mech2, 3),
        mech3_s=round(t_mech3, 3),
        mech4_s=round(t_mech4, 3),
        mech5_s=round(t_mech5, 3),
        mech6_s=round(t_mech6, 3),
        sources_fetched=len(_source_docs_cache),
        added=(
            mech1_total
            + mech2_total
            + mech3_total
            + mech4_total
            + mech5_total
            + mech6_total
        ),
    )
    logger.debug("cross_ref.mech4_added", count=mech4_total)
    logger.debug("cross_ref.mech5_added", count=mech5_total)
    logger.debug("cross_ref.mech6_added", count=mech6_total)

    # Insert bbox siblings right after their parent passage so they stay adjacent
    # in the ranked list and don't get pushed past the [:30] cutoff.
    result: list[dict] = []
    emitted_bbox_siblings: set[tuple[str, str]] = set()
    for passage in passages:
        result.append(passage)
        meta = passage.get("metadata", {})
        source, page_no, bbox = (
            meta.get("source"),
            meta.get("page_no"),
            meta.get("bbox"),
        )
        siblings = [
            p
            for p in bbox_extra
            if p["metadata"].get("source") == source
            and p["metadata"].get("page_no") == page_no
            and p["metadata"].get("bbox") == bbox
        ]
        # Several original passages can share this bbox. Keep a sibling next
        # to its first anchor, without reinserting it for subsequent anchors.
        for sibling in siblings:
            key = (sibling["metadata"].get("source", ""), sibling["text"])
            if key not in emitted_bbox_siblings:
                emitted_bbox_siblings.add(key)
                result.append(sibling)
    # Place bounded gap-fill and legal-alias hits before mech2 BM25 tail so [:30] keeps them.
    result.extend(gap_extra)
    result.extend(alias_extra)
    # Append remaining extra (mechanisms 1-3) at the end
    result.extend(extra)
    return result
