"""Clean public beta FastAPI entrypoint for Yandex Serverless Containers.

Separate from legacy ``api.py``:
- Swagger/OpenAPI/ReDoc disabled (``docs_url=None, redoc_url=None, openapi_url=None``)
- No ``/query``, ``/retrieve``, or ``SlowAPIMiddleware``
- Daily budget & feedback counters in Yandex YDB Serverless (SQLite fallback in dev/tests)
- PII masking (phone/email/INN/SNILS) before LLM; zero raw question logging/storage
- Visual proof disabled; prebuilt BM25 + centroid + warmup in lifespan before ``/health/ready = 200``

Run locally:
    uvicorn public_api:app --host 0.0.0.0 --port 8080 --workers 1
"""

# ANCHOR: public beta HTTP entrypoint (health, config, corpus, query, feedback, static UI).
# Blocking RAG execution runs in sync `def` route so FastAPI runs it in the threadpool.

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import structlog
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

from utils.logging import configure_logging  # noqa: E402

configure_logging()

from src.infra.llm_factory import apply_ipv6_patch_for_googleapis  # noqa: E402

apply_ipv6_patch_for_googleapis()

from src.public_beta import (  # noqa: E402
    PublicBetaSettings,
    PublicFeedbackRequest,
    PublicQueryResponse,
    QueueFullError,
    QueueLimiter,
    build_title_lookup,
    estimate_query_cost_rub,
    load_corpus_public_meta,
    map_graph_result_to_public,
    mask_pii,
    notify_dislike_telegram,
    resolve_snapshot_id,
    utc_day_str,
    verify_invite_code,
)
from src.public_store import PublicCounterStore, create_public_store  # noqa: E402
from src.v7.runner import run_query as run_v7_query  # noqa: E402

logger = structlog.get_logger()

STATIC_PUBLIC_DIR = Path(__file__).resolve().parent / "static" / "public"


class PublicQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


def create_public_app(
    *,
    beta_settings: PublicBetaSettings | None = None,
    counter_store: PublicCounterStore | None = None,
    pipeline: Any | None = None,
    skip_startup_load: bool = False,
) -> FastAPI:
    """Application factory (enables clean offline TestClient injection in tests)."""
    cfg = beta_settings or PublicBetaSettings()
    corpus_meta = load_corpus_public_meta(cfg.PUBLIC_CORPUS_META_PATH)
    title_lookup = build_title_lookup(corpus_meta)
    snapshot_id = resolve_snapshot_id(cfg.PUBLIC_SNAPSHOT_ID)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.cfg = cfg
        app.state.corpus_meta = corpus_meta
        app.state.title_lookup = title_lookup
        app.state.snapshot_id = snapshot_id
        app.state.limiter = QueueLimiter(
            max_concurrent=cfg.PUBLIC_MAX_CONCURRENT,
            max_queue=cfg.PUBLIC_MAX_QUEUE,
        )
        app.state.store = counter_store or create_public_store(
            ydb_endpoint=cfg.YDB_ENDPOINT,
            ydb_database=cfg.YDB_DATABASE,
            sqlite_path=cfg.PUBLIC_SQLITE_PATH,
        )
        app.state.owns_store = counter_store is None
        app.state.pipeline = pipeline
        app.state.ready = pipeline is not None

        if not skip_startup_load and app.state.pipeline is None:
            t0 = time.perf_counter()
            logger.info("public_api.startup.begin", snapshot_id=snapshot_id)
            try:
                from src.backends.vector_store import get_vector_store_backend
                from src.v7.bridge import build_full_v7_runtime, warmup_runtime
                from src.v7.graph import build_graph

                vector_store = get_vector_store_backend(load_existing=True)
                runtime = build_full_v7_runtime(vector_store, enable_visual_proof=False)
                app.state.pipeline = build_graph(runtime=runtime).compile()
                warmup_timings = warmup_runtime(runtime)
                app.state.ready = True
                logger.info(
                    "public_api.startup.ready",
                    snapshot_id=snapshot_id,
                    total_s=round(time.perf_counter() - t0, 3),
                    **warmup_timings,
                )
            except Exception as exc:
                app.state.ready = False
                logger.error(
                    "public_api.startup.failed",
                    error_type=type(exc).__name__,
                    error=str(exc),
                    exc_info=True,
                )

        yield

        app.state.ready = False
        app.state.pipeline = None
        if app.state.owns_store and app.state.store is not None:
            try:
                app.state.store.close()
            except Exception:
                pass
        logger.info("public_api.shutdown")

    app = FastAPI(
        title="Regulatory RAG Public Beta",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        req_id = uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; object-src 'none'; base-uri 'self'; "
            "frame-ancestors 'none'"
        )
        return response

    @app.get("/health/live")
    def health_live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    def health_ready(request: Request):
        if not getattr(request.app.state, "ready", False):
            return JSONResponse(
                status_code=503,
                content={"status": "warming_up"},
            )
        return {
            "status": "ready",
            "snapshot_id": request.app.state.snapshot_id,
        }

    @app.get("/api/config")
    def api_config(request: Request) -> dict[str, Any]:
        app_cfg: PublicBetaSettings = request.app.state.cfg
        return {
            "invite_required": bool(app_cfg.PUBLIC_INVITE_CODE.strip()),
            "min_question_len": app_cfg.PUBLIC_MIN_QUESTION_LEN,
            "max_question_len": app_cfg.PUBLIC_MAX_QUESTION_LEN,
            "snapshot_id": request.app.state.snapshot_id,
            "corpus_count": len(request.app.state.corpus_meta),
        }

    @app.get("/api/corpus")
    def api_corpus(request: Request) -> dict[str, Any]:
        docs = [d.model_dump() for d in request.app.state.corpus_meta]
        return {
            "snapshot_id": request.app.state.snapshot_id,
            "count": len(docs),
            "documents": docs,
        }

    @app.post("/api/query", response_model=PublicQueryResponse)
    def api_query(
        body: PublicQueryRequest,
        request: Request,
        x_invite_code: str | None = Header(default=None, alias="X-Invite-Code"),
    ) -> PublicQueryResponse:
        app_cfg: PublicBetaSettings = request.app.state.cfg
        if not verify_invite_code(x_invite_code, app_cfg.PUBLIC_INVITE_CODE):
            raise HTTPException(
                status_code=401,
                detail="Нужен действующий инвайт-код для доступа к бета-версии.",
            )

        cleaned = body.question.strip()
        if (
            len(cleaned) < app_cfg.PUBLIC_MIN_QUESTION_LEN
            or len(cleaned) > app_cfg.PUBLIC_MAX_QUESTION_LEN
        ):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Длина вопроса должна быть от {app_cfg.PUBLIC_MIN_QUESTION_LEN} "
                    f"до {app_cfg.PUBLIC_MAX_QUESTION_LEN} символов."
                ),
            )

        if (
            not getattr(request.app.state, "ready", False)
            or request.app.state.pipeline is None
        ):
            raise HTTPException(
                status_code=503,
                detail="Сервис запускается и прогревает базу. Повторите запрос через несколько секунд.",
            )

        limiter: QueueLimiter = request.app.state.limiter
        store: PublicCounterStore = request.app.state.store
        day = utc_day_str()

        try:
            with limiter.slot():
                budget = store.check_and_reserve_query(
                    day,
                    max_queries=app_cfg.PUBLIC_DAILY_QUERY_LIMIT,
                    max_rub=app_cfg.PUBLIC_DAILY_RUB_LIMIT,
                )
                if not budget.allowed:
                    raise HTTPException(
                        status_code=429,
                        detail=(
                            "На сегодня дневной лимит бесплатной беты исчерпан. "
                            "Лимит обновится в 00:00 UTC (03:00 МСК)."
                        ),
                    )

                masked_question, masked_kinds = mask_pii(cleaned)
                if masked_kinds:
                    logger.info(
                        "public_api.pii_masked",
                        request_id=getattr(request.state, "request_id", ""),
                        kinds=masked_kinds,
                    )

                started = time.perf_counter()
                # writer=None: never persist raw questions in beta (152-FZ hygiene).
                state, query_id = run_v7_query(
                    request.app.state.pipeline,
                    masked_question,
                    source="api",
                    writer=None,
                )
                elapsed = time.perf_counter() - started

                cost_rub = estimate_query_cost_rub(
                    state,
                    usd_to_rub=app_cfg.PUBLIC_USD_TO_RUB,
                    min_cost_rub=app_cfg.PUBLIC_MIN_QUERY_COST_RUB,
                )
                try:
                    store.add_cost_rub(day, cost_rub)
                except Exception as exc:
                    logger.warning(
                        "public_api.store_cost_failed",
                        error_type=type(exc).__name__,
                    )

                resp = map_graph_result_to_public(
                    state,
                    query_id=query_id,
                    elapsed_sec=elapsed,
                    snapshot_id=request.app.state.snapshot_id,
                    title_lookup=request.app.state.title_lookup,
                    pii_masked=bool(masked_kinds),
                )
                logger.info(
                    "public_api.query.done",
                    query_id=query_id,
                    status=resp.status,
                    passages=len(resp.passages),
                    elapsed_sec=resp.elapsed_sec,
                    cost_rub=cost_rub,
                )
                return resp
        except QueueFullError:
            raise HTTPException(
                status_code=503,
                detail="Сейчас много одновременных запросов. Пожалуйста, повторите через 10–15 секунд.",
            ) from None

    @app.post("/api/feedback")
    def api_feedback(
        body: PublicFeedbackRequest,
        request: Request,
        x_invite_code: str | None = Header(default=None, alias="X-Invite-Code"),
    ) -> dict[str, Any]:
        app_cfg: PublicBetaSettings = request.app.state.cfg
        if not verify_invite_code(x_invite_code, app_cfg.PUBLIC_INVITE_CODE):
            raise HTTPException(
                status_code=401,
                detail="Нужен действующий инвайт-код для отправки оценки.",
            )

        store: PublicCounterStore = request.app.state.store
        day = utc_day_str()
        store.record_feedback(day, body.verdict)

        notified = False
        if body.verdict == -1:
            notified = notify_dislike_telegram(
                bot_token=app_cfg.TG_BOT_TOKEN,
                chat_id=app_cfg.TG_ADMIN_CHAT_ID,
                query_id=body.query_id,
                reason_tag=body.reason_tag,
                comment=body.comment,
                snapshot_id=request.app.state.snapshot_id,
            )

        logger.info(
            "public_api.feedback.saved",
            query_id=body.query_id,
            verdict=body.verdict,
            reason_tag=body.reason_tag,
            notified=notified,
        )
        return {"ok": True, "query_id": body.query_id}

    if STATIC_PUBLIC_DIR.is_dir():
        app.mount(
            "/static/public",
            StaticFiles(directory=str(STATIC_PUBLIC_DIR)),
            name="public_static",
        )

    @app.get("/", include_in_schema=False)
    def index_page():
        index_file = STATIC_PUBLIC_DIR / "index.html"
        if not index_file.is_file():
            return JSONResponse(
                status_code=404, content={"detail": "Public UI not installed"}
            )
        return FileResponse(index_file)

    return app


app = create_public_app()
