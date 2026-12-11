"""V7: pack_context — владелец подготовки контекста до вердикта.

Всё, что может убавить или изменить доказательство, происходит ДО вердикта.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import logging
import re
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional

from src.indexing.parent_context import (
    ParentStats,
    parent_cache_version,
    replace_parents,
)
from src.v7.config import v7_config
from src.v7.context_format import _chunk_header
from src.v7.contract import PackResult, PackStatus
from src.v7.gap import build_gap
from src.v7.hard_gates import sanitize_for_llm
from src.v7.nlp_core import passage_identity

# ANCHOR: стабильная версия кандидата для кеша упаковки.
# Input: passages + retrieval plan + active query. Output: SHA-256 key.
# Key invariant: порядок пассажей не влияет, их текст влияет.

_SEP = "|"
_FOOTNOTE_PREFIX_RE = re.compile(r"^\s*(?:-{3,}\s*(?:<\d+>|\(\d+\)|\*+)|<\d+>)\s+")


def _dedup_repeated_footnotes(passages: List[dict]) -> List[dict]:
    """Collapse identical numbered footnotes within one source before slot capping.

    Regulatory PDFs (e.g. 223н.pdf) repeat the exact same footnote under many
    footnote numbers (<3>, <4>, <12>, <14>), crowding out substantive clauses.
    Non-footnote passages pass through untouched.
    """
    seen_footnotes: set[tuple[str, str]] = set()
    result: List[dict] = []
    for p in passages:
        text = p.get("text", "")
        m = _FOOTNOTE_PREFIX_RE.match(text)
        if m:
            body = " ".join(text[m.end() :].split()).lower()
            if body:
                key = (_passage_source(p), body)
                if key in seen_footnotes:
                    continue
                seen_footnotes.add(key)
        result.append(p)
    return result


# Надбавка на заголовок чанка ("[3] (HIGH) [Источник: …; Раздел: …]"),
# который bridge приписывает каждому пассажу. Без неё бюджет упаковки
# систематически занижает размер промпта.
HEADER_TOKENS_ALLOWANCE = 48

logger = logging.getLogger(__name__)

# ─── DI: expander инжектится один раз при старте (bridge.init_v7_pipeline) ───

_crossref_expander: Optional[
    Callable[[List[dict], str, Optional[dict]], List[dict]]
] = None
_UNSET = object()


@dataclass(frozen=True)
class PackLimits:
    max_passages: int
    token_budget: int

    def __post_init__(self) -> None:
        if self.max_passages <= 0 or self.token_budget <= 0:
            raise ValueError("pack limits must be positive")


def set_crossref_expander(
    fn: Optional[Callable[[List[dict], str, Optional[dict]], List[dict]]],
) -> None:
    """Инжект расширителя перекрёстных ссылок.

    Это единственная точка вызова expander во всём пайплайне: решающий код
    не расширяет ничего.
    """
    global _crossref_expander
    _crossref_expander = fn


def candidate_version(
    passages: List[dict],
    plan: dict,
    query: str,
    filters: dict | None = None,
    limits: PackLimits | None = None,
) -> str:
    """Стабильный ключ версии кандидата.

    Включает идентичность И текст пассажей (enrichment меняет текст при том же
    chunk_id), снимок плана и запрос, с которым работает expander. Не зависит
    от порядка списка: инвариант «expander один раз на версию» иначе непроверяем.
    """
    ids = sorted(
        f"{passage_identity(p)}#{hashlib.sha256(json.dumps([p.get('text') or '', p.get('metadata') or {}], sort_keys=True, default=str).encode('utf-8')).hexdigest()[:16]}"
        for p in passages
    )
    plan_snapshot = json.dumps(plan or {}, sort_keys=True, default=str)
    filter_snapshot = json.dumps(filters or {}, sort_keys=True, default=str)
    limits_snapshot = json.dumps(
        (
            {
                "max_passages": limits.max_passages,
                "token_budget": limits.token_budget,
            }
            if limits
            else {}
        ),
        sort_keys=True,
    )
    raw = (
        _SEP.join(ids)
        + _SEP
        + plan_snapshot
        + _SEP
        + filter_snapshot
        + _SEP
        + limits_snapshot
        + _SEP
        + (query or "")
    )
    if v7_config.PARENT_CONTEXT_ENABLE:
        raw += _SEP + parent_cache_version(
            v7_config.PARENT_MAX_CHARS,
            mode=v7_config.PARENT_CONTEXT_MODE,
            sidecar_path=v7_config.PARENT_SIDECAR_PATH,
        )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def approx_tokens(text: str) -> int:
    """То же приближение, что использовал bridge: 4 символа на токен."""
    return len(text) // 4


def passage_cost(p: dict) -> int:
    """Стоимость пассажа в промпте: текст плюс заголовок, который допишет bridge."""
    return approx_tokens(p.get("text", "")) + max(
        HEADER_TOKENS_ALLOWANCE, approx_tokens(_chunk_header(0, p)) + 1
    )


def _passage_source(p: dict) -> str:
    return (p.get("metadata") or {}).get("source") or p.get("doc_id", "")


def _merge_new_at_tail(base: List[dict], expanded: List[dict]) -> List[dict]:
    """Вернуть ``base``, затем закрывающие ссылки и остальное расширение.

    Реальный expander вставляет bbox-соседей рядом с родителем; отдавать этот
    порядок дальше — значит вытолкнуть исходный чанк из головы списка (#30).
    Но простое добавление всего нового в хвост тоже ошибочно: лимит чанков мог
    отсечь найденный expander-ом текст пункта раньше нерелевантных соседей.
    """
    seen = {(_passage_source(p), p.get("text", "")) for p in base}
    tail = []
    for passage in expanded:
        key = (_passage_source(passage), passage.get("text", ""))
        if key not in seen:
            seen.add(key)
            tail.append(passage)

    # Стабильный greedy-проход: переносим вперёд только пассажи, которые
    # уменьшают множество открытых ссылок из исходного top-5. Порядок base и
    # относительный порядок остальных результатов expander сохраняются.
    prioritized: List[dict] = []
    remaining = list(tail)
    resolve_in = list(base)
    open_refs = set(build_gap(base, resolve_in=resolve_in)["open"])
    while open_refs:
        chosen = None
        chosen_open = open_refs
        for i, passage in enumerate(remaining):
            candidate_open = set(
                build_gap(base, resolve_in=resolve_in + [passage])["open"]
            )
            if len(candidate_open) < len(chosen_open):
                chosen = i
                chosen_open = candidate_open
        if chosen is None:
            break
        passage = remaining.pop(chosen)
        prioritized.append(passage)
        resolve_in.append(passage)
        open_refs = chosen_open

    core_base = [
        p for p in base if (p.get("metadata") or {}).get("corpus_role") != "catalog"
    ]
    catalog_base = [
        p for p in base if (p.get("metadata") or {}).get("corpus_role") == "catalog"
    ]
    return core_base + prioritized + catalog_base + remaining


def pack_context(
    passages: List[dict],
    query: str,
    plan: dict,
    *,
    cache: Optional[Dict[str, PackResult]] = None,
    crossref_expander=_UNSET,
    filters: dict | None = None,
    limits: PackLimits | None = None,
) -> PackResult:
    """Упаковать кандидата в контекст, который увидит генератор.

    Порядок (спек §1): expand → parent (opt-in) → sanitize → обрезка MAX_CHUNKS_FOR_LLM →
    бюджет токенов. degraded (expander упал) запрещает снимать refs_resolved
    (см. validate_context). Вход не мутируется; кеш отдаёт копию.
    """
    if not passages:
        return {"final_context": [], "status": "ok", "dropped": 0}

    key = candidate_version(passages, plan, query, filters, limits)
    if cache is not None and key in cache:
        return copy.deepcopy(cache[key])

    status: PackStatus = "ok"
    working = copy.deepcopy(passages)

    expander = _crossref_expander if crossref_expander is _UNSET else crossref_expander
    if expander is not None:
        try:
            parameters = inspect.signature(expander).parameters.values()
            accepts_filters = "filters" in inspect.signature(
                expander
            ).parameters or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters
            )
            expanded = list(
                expander(copy.deepcopy(working), query, filters)
                if accepts_filters
                else expander(copy.deepcopy(working), query)
            )
            if expanded:
                working = _merge_new_at_tail(working, expanded)
        except Exception as exc:  # noqa: BLE001 — живой запрос не должен умирать
            logger.warning("pack_context: expansion failed: %s", exc)
            status = "degraded"
            working = copy.deepcopy(passages)

    working = _dedup_repeated_footnotes(working)

    parent_stats = None
    if v7_config.PARENT_CONTEXT_ENABLE:
        parent_stats = ParentStats()
        working = replace_parents(
            working,
            v7_config.PARENT_MAX_CHARS,
            stats=parent_stats,
            mode=v7_config.PARENT_CONTEXT_MODE,
            sidecar_path=v7_config.PARENT_SIDECAR_PATH,
        )

    packed = [{**p, "text": sanitize_for_llm(p.get("text", ""))} for p in working]

    n_before = len(packed)
    max_passages = limits.max_passages if limits else v7_config.MAX_CHUNKS_FOR_LLM
    packed = packed[:max_passages]

    budget = limits.token_budget if limits else v7_config.PACK_TOKEN_BUDGET
    kept: List[dict] = []
    spent = 0
    for p in packed:
        cost = passage_cost(p)
        if spent + cost > budget:
            break
        kept.append(p)
        spent += cost

    result: PackResult = {
        "final_context": kept,
        "status": status,
        "dropped": n_before - len(kept),
    }
    if parent_stats is not None:
        # Empty slots relative to the effective limit, including short inputs.
        parent_stats.slots_lost = max(0, max_passages - len(kept))
        result["parent_context"] = asdict(parent_stats)
    if cache is not None:
        cache[key] = copy.deepcopy(result)
    return result
