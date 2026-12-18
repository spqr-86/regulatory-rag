"""Domain logic for public beta: settings, PII masking, corpus metadata, DTO mapping, queue limiter, Telegram alerts."""

# ANCHOR: public-beta boundary helpers. Masks phones/emails/INN/SNILS before LLM,
# maps V7 state to safe public status without leaking internal abstain_reason,
# enforces bounded concurrency + queue cap, and sends plain-text Telegram alerts on dislikes.

from __future__ import annotations

import hmac
import re
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

import httpx
import structlog
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from config.settings import settings as app_settings
from src.pricing import cost_for_usages, provider_cost

logger = structlog.get_logger()

PublicStatus = Literal["answered", "abstain", "clarify", "oos"]

# ── Settings ─────────────────────────────────────────────────────────────────


class PublicBetaSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    PUBLIC_INVITE_CODE: str = ""
    PUBLIC_MIN_QUESTION_LEN: int = Field(default=3, ge=1)
    PUBLIC_MAX_QUESTION_LEN: int = Field(default=600, ge=20, le=2000)
    PUBLIC_DAILY_RUB_LIMIT: float = Field(default=200.0, gt=0.0)
    PUBLIC_DAILY_QUERY_LIMIT: int = Field(default=300, gt=0)
    PUBLIC_MAX_CONCURRENT: int = Field(default=3, ge=1)
    PUBLIC_MAX_QUEUE: int = Field(default=6, ge=0)
    PUBLIC_USD_TO_RUB: float = Field(default=100.0, gt=0.0)
    PUBLIC_MIN_QUERY_COST_RUB: float = Field(default=0.05, ge=0.0)
    PUBLIC_SNAPSHOT_ID: str = ""
    PUBLIC_CORPUS_META_PATH: str = "config/corpus_public_meta.yaml"

    YDB_ENDPOINT: str = ""
    YDB_DATABASE: str = ""
    PUBLIC_SQLITE_PATH: str = "/tmp/public_beta_counters.sqlite3"

    TG_BOT_TOKEN: str = ""
    TG_ADMIN_CHAT_ID: str = ""


# ── Pydantic DTOs ────────────────────────────────────────────────────────────


class CorpusDocumentMeta(BaseModel):
    source: str
    title: str
    category: Literal["ОТ", "ПБ", "Общее"]
    edition: str


class PublicPassage(BaseModel):
    doc_title: str
    section: str
    text: str


class PublicQueryResponse(BaseModel):
    query_id: str
    status: PublicStatus
    answer: str
    passages: list[PublicPassage]
    elapsed_sec: float
    snapshot_id: str
    pii_masked: bool = False


class PublicFeedbackRequest(BaseModel):
    query_id: str = Field(..., min_length=4, max_length=64)
    verdict: Literal[1, -1]
    reason_tag: str = Field(default="", max_length=80)
    comment: str = Field(default="", max_length=500)


# ── Corpus Metadata Loader ───────────────────────────────────────────────────


def load_corpus_public_meta(
    meta_path: str | Path = "config/corpus_public_meta.yaml",
) -> list[CorpusDocumentMeta]:
    path = Path(meta_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent.parent / path
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    docs = raw.get("documents") or []
    return [CorpusDocumentMeta.model_validate(item) for item in docs]


def build_title_lookup(docs: list[CorpusDocumentMeta]) -> dict[str, str]:
    return {doc.source: doc.title for doc in docs}


def resolve_snapshot_id(configured_id: str = "") -> str:
    if configured_id.strip():
        return configured_id.strip()
    return Path(app_settings.CHROMA_DB_PATH).resolve().name


# ── Invite Verification ──────────────────────────────────────────────────────


def verify_invite_code(provided: str | None, expected: str) -> bool:
    """Constant-time invite check. Always True when expected is empty (open beta)."""
    secret = expected.strip()
    if not secret:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.strip(), secret)


# ── PII Masking (152-FZ hygiene before LLM) ──────────────────────────────────

_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-()]*\d{2}[\s\-()]*\d{2}(?!\d)"
)
_LABELED_INN_RE = re.compile(r"(?i)\b(ИНН)\s*(?:[:№#\-]\s*)?\d{10}(?:\d{2})?\b")
_SNILS_RE = re.compile(
    r"(?i)(?:СНИЛС\s*(?:[:№#\-]\s*)?)?\b\d{3}[-\s]\d{3}[-\s]\d{3}[-\s]\d{2}\b"
)
# Standalone 10- or 12-digit numbers (INN) not attached to dots/hyphens/norm suffixes.
_BARE_INN_RE = re.compile(r"(?<![\d.\-/])\b(?:\d{12}|\d{10})\b(?![\d.\-/])")


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Mask emails, Russian phone numbers, INN, and SNILS before sending to LLM.

    Leaves regulatory identifiers (2464, 1479, 123-ФЗ, СП 1.13130.2020, dates) intact.
    Returns ``(masked_text, list_of_masked_categories)``.
    """
    masked = text
    kinds: list[str] = []

    masked, n = _EMAIL_RE.subn("[EMAIL]", masked)
    if n:
        kinds.append("email")

    masked, n = _PHONE_RE.subn("[ТЕЛЕФОН]", masked)
    if n:
        kinds.append("phone")

    masked, n = _SNILS_RE.subn("[СНИЛС]", masked)
    if n:
        kinds.append("snils")

    masked, n = _LABELED_INN_RE.subn(r"\1 [ИНН]", masked)
    inn_hits = n
    masked, n = _BARE_INN_RE.subn("[ИНН]", masked)
    inn_hits += n
    if inn_hits:
        kinds.append("inn")

    return masked, kinds


# ── Bounded Concurrency + Queue Limiter ──────────────────────────────────────


class QueueFullError(Exception):
    """Raised when both active slots and waiting queue slots are exhausted."""


class QueueLimiter:
    """BoundedSemaphore with explicit waiting-queue cap (e.g. 3 active + 6 waiting)."""

    def __init__(self, max_concurrent: int = 3, max_queue: int = 6) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        if max_queue < 0:
            raise ValueError("max_queue must be >= 0")
        self._max_total = max_concurrent + max_queue
        self._lock = threading.Lock()
        self._in_flight = 0
        self._sem = threading.BoundedSemaphore(max_concurrent)

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    @contextmanager
    def slot(self) -> Iterator[None]:
        with self._lock:
            if self._in_flight >= self._max_total:
                raise QueueFullError("Server busy")
            self._in_flight += 1
        acquired = False
        try:
            self._sem.acquire()
            acquired = True
            yield
        finally:
            if acquired:
                self._sem.release()
            with self._lock:
                self._in_flight -= 1


# ── V7 Result → Public Response Mapping ──────────────────────────────────────


def _extract_section(meta: dict[str, Any]) -> str:
    parts: list[str] = []
    if meta.get("article"):
        parts.append(f"ст. {meta['article']}")
    if meta.get("part"):
        parts.append(f"ч. {meta['part']}")
    if meta.get("clause"):
        parts.append(f"п. {meta['clause']}")
    elif meta.get("point"):
        parts.append(f"п. {meta['point']}")
    parent_section = (meta.get("parent_section") or "").strip()
    if parent_section:
        parts.append(parent_section)
    elif meta.get("page_no"):
        parts.append(f"стр. {meta['page_no']}")
    return " · ".join(parts) if parts else "Фрагмент документа"


def classify_public_status(state: dict[str, Any]) -> PublicStatus:
    """Classify V7 terminal state into public status without leaking internals."""
    if state.get("intent") == "noise":
        return "oos"
    if state.get("clarify_message"):
        return "clarify"
    if state.get("abstain_reason") or state.get("generation_failed"):
        return "abstain"
    return "answered"


def estimate_query_cost_rub(
    state: dict[str, Any],
    *,
    usd_to_rub: float = 100.0,
    min_cost_rub: float = 0.05,
) -> float:
    """Compute conservative RUB cost from V7 llm_usage (provider cost or rate card)."""
    usages = list(state.get("llm_usage") or [])
    if not usages:
        return min_cost_rub
    prov = provider_cost(usages)
    card = cost_for_usages(usages)
    usd = max(
        float(prov.get("provider_cost_usd") or 0.0), float(card.get("cost_usd") or 0.0)
    )
    return max(min_cost_rub, round(usd * usd_to_rub, 4))


def map_graph_result_to_public(
    state: dict[str, Any],
    *,
    query_id: str,
    elapsed_sec: float,
    snapshot_id: str,
    title_lookup: dict[str, str],
    pii_masked: bool = False,
    max_passages: int = 8,
) -> PublicQueryResponse:
    """Transform V7 graph state into sanitized public response (zero internal leaks)."""
    status = classify_public_status(state)
    answer = (state.get("answer") or "").strip()
    if status == "clarify" and not answer:
        answer = (state.get("clarify_message") or "").strip()
    if not answer:
        answer = (
            "Не удалось сформировать ответ по базе нормативных актов. "
            "Попробуйте уточнить формулировку вопроса."
        )

    raw_passages = state.get("final_context") or state.get("final_passages") or []
    passages: list[PublicPassage] = []
    if status == "answered":
        for item in raw_passages[:max_passages]:
            text = (item.get("text") or "").strip()
            if not text or "Error: File not found" in text:
                continue
            meta = item.get("metadata") or {}
            source = str(meta.get("source") or item.get("doc_id") or "").strip()
            doc_title = title_lookup.get(source, source or "Нормативный документ")
            passages.append(
                PublicPassage(
                    doc_title=doc_title,
                    section=_extract_section(meta),
                    text=text,
                )
            )

    return PublicQueryResponse(
        query_id=query_id,
        status=status,
        answer=answer,
        passages=passages,
        elapsed_sec=round(max(0.0, elapsed_sec), 2),
        snapshot_id=snapshot_id,
        pii_masked=pii_masked,
    )


def utc_day_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# ── Telegram Dislike Alert (plain text, parse_mode=None) ─────────────────────


def notify_dislike_telegram(
    *,
    bot_token: str,
    chat_id: str,
    query_id: str,
    reason_tag: str,
    comment: str,
    snapshot_id: str,
    timeout_s: float = 5.0,
) -> bool:
    """Send plain-text dislike alert to admin chat (parse_mode omitted to prevent injection)."""
    token = bot_token.strip()
    target_chat = chat_id.strip()
    if not token or not target_chat:
        return False

    lines = [
        "Regulatory RAG Beta — получен дизлайк",
        f"query_id: {query_id}",
        f"snapshot: {snapshot_id}",
    ]
    if reason_tag.strip():
        lines.append(f"причина: {reason_tag.strip()}")
    if comment.strip():
        lines.append(f"комментарий: {comment.strip()[:500]}")

    payload = {
        "chat_id": target_chat,
        "text": "\n".join(lines),
        # Explicitly omit parse_mode (None) so user text cannot inject markup.
    }
    try:
        resp = httpx.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json=payload,
            timeout=timeout_s,
        )
        if resp.status_code != 200:
            logger.warning(
                "public_feedback.telegram_http_error",
                status_code=resp.status_code,
            )
            return False
        return True
    except Exception as exc:
        logger.warning("public_feedback.telegram_failed", error_type=type(exc).__name__)
        return False
