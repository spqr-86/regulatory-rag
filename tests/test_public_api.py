"""Unit and TestClient tests for public_api.py, src/public_beta.py, and src/public_store.py."""

# ANCHOR: verifies all HTTP statuses (200/401/404/422/429/503), PII masking,
# zero abstain_reason leakage, corpus metadata sync, SQLite counters, concurrency cap,
# and plain-text Telegram dislike alerts (parse_mode omitted).

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient

from public_api import create_public_app
from src.public_beta import (
    FeedbackTokenGuard,
    PublicBetaSettings,
    QueueFullError,
    QueueLimiter,
    SlidingWindowLimiter,
    classify_public_status,
    estimate_query_cost_rub,
    load_corpus_public_meta,
    mask_pii,
    notify_dislike_telegram,
)
from src.public_store import SqlitePublicStore, YdbPublicStore, create_public_store

pytestmark = pytest.mark.unit


# ── Corpus metadata sync ─────────────────────────────────────────────────────


def test_corpus_public_meta_matches_document_titles_1_to_1():
    root = Path(__file__).resolve().parent.parent
    titles = (
        yaml.safe_load(
            (root / "config" / "document_titles.yaml").read_text(encoding="utf-8")
        )
        or {}
    )["titles"]
    meta_docs = load_corpus_public_meta(root / "config" / "corpus_public_meta.yaml")

    assert len(meta_docs) == 26
    assert {d.source for d in meta_docs} == set(titles.keys())
    for doc in meta_docs:
        assert doc.title == titles[doc.source]
        assert doc.edition.strip()


# ── PII masking ──────────────────────────────────────────────────────────────


def test_mask_pii_redacts_contacts_and_ids_without_touching_norm_numbers():
    raw = (
        "Сотрудник Иванов (тел. +7 (916) 555-12-34, 89165550011, "
        "ivanov@corp.ru, ИНН 7707083893, СНИЛС 123-456-789 01) "
        "спрашивает про п. 14 Приказа 29н, Постановление 2464, 1479, "
        "123-ФЗ, СП 1.13130.2020 и ред. от 30.06.2026."
    )
    masked, kinds = mask_pii(raw)

    assert "ivanov@corp.ru" not in masked
    assert "916" not in masked
    assert "7707083893" not in masked
    assert "123-456-789 01" not in masked
    assert "[EMAIL]" in masked
    assert "[ТЕЛЕФОН]" in masked
    assert "[ИНН]" in masked
    assert "[СНИЛС]" in masked
    assert set(kinds) == {"email", "phone", "snils", "inn"}

    # Normative references must survive intact.
    for keep in ("29н", "2464", "1479", "123-ФЗ", "СП 1.13130.2020", "30.06.2026"):
        assert keep in masked


def test_mask_pii_leaves_clean_regulatory_question_untouched():
    q = "Какова периодичность повторного инструктажа по охране труда по ПП 2464?"
    masked, kinds = mask_pii(q)
    assert masked == q
    assert kinds == []


# ── Status classification ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"intent": "noise", "abstain_reason": "domain_gate"}, "oos"),
        ({"clarify_message": "Уточните категорию работника"}, "clarify"),
        ({"abstain_reason": "score 0.21 < 0.50"}, "abstain"),
        ({"generation_failed": True}, "abstain"),
        ({"answer": "По п. 14 ПП 2464 ..."}, "answered"),
    ],
)
def test_classify_public_status(state, expected):
    assert classify_public_status(state) == expected


# ── SQLite counter store ─────────────────────────────────────────────────────


def test_sqlite_store_enforces_query_and_rub_limits_and_counts_feedback(tmp_path):
    store = SqlitePublicStore(tmp_path / "counters.sqlite3")
    try:
        r1 = store.check_and_reserve_query("2026-12-18", max_queries=2, max_rub=10.0)
        assert r1.allowed and r1.counters.queries == 1
        store.add_cost_rub("2026-12-18", 4.5)

        r2 = store.check_and_reserve_query("2026-12-18", max_queries=2, max_rub=10.0)
        assert r2.allowed and r2.counters.queries == 2

        r3 = store.check_and_reserve_query("2026-12-18", max_queries=2, max_rub=10.0)
        assert not r3.allowed and r3.reason == "daily_query_limit"

        # Exceed RUB limit on next day
        r4 = store.check_and_reserve_query("2026-12-19", max_queries=100, max_rub=5.0)
        assert r4.allowed
        store.add_cost_rub("2026-12-19", 5.5)
        r5 = store.check_and_reserve_query("2026-12-19", max_queries=100, max_rub=5.0)
        assert not r5.allowed and r5.reason == "daily_rub_limit"

        store.record_feedback("2026-12-18", 1)
        store.record_feedback("2026-12-18", -1)
        store.record_feedback("2026-12-18", -1)
        c = store.get_daily_counters("2026-12-18")
        assert (c.likes, c.dislikes) == (1, 2)
    finally:
        store.close()


# ── QueueLimiter ─────────────────────────────────────────────────────────────


def test_queue_limiter_rejects_when_active_plus_queue_full():
    limiter = QueueLimiter(max_concurrent=1, max_queue=1)
    entered = threading.Event()
    release = threading.Event()
    queued_started = threading.Event()

    def worker1():
        with limiter.slot():
            entered.set()
            release.wait(timeout=3)

    def worker2():
        queued_started.set()
        with limiter.slot():
            pass

    t1 = threading.Thread(target=worker1)
    t1.start()
    assert entered.wait(timeout=2)

    t2 = threading.Thread(target=worker2)
    t2.start()
    assert queued_started.wait(timeout=2)
    # Wait until worker2 increments in_flight to 2
    deadline = time.monotonic() + 2.0
    while limiter.in_flight < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert limiter.in_flight == 2

    with pytest.raises(QueueFullError):
        with limiter.slot():
            pass

    release.set()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert limiter.in_flight == 0


# ── Telegram dislike alert ───────────────────────────────────────────────────


def test_notify_dislike_telegram_sends_plain_text_and_masks_pii():
    mock_resp = MagicMock(status_code=200)
    with patch("src.public_beta.httpx.post", return_value=mock_resp) as post_spy:
        ok = notify_dislike_telegram(
            bot_token="123:abc",
            chat_id="999",
            query_id="q-1234",
            reason_tag="Неверная норма",
            comment="<b>тег</b> мой тел +7 916 555-11-22 почта a@b.ru ИНН 7707083893",
            snapshot_id="build-x7y10jem",
        )
    assert ok is True
    post_spy.assert_called_once()
    payload = post_spy.call_args.kwargs["json"]
    assert "parse_mode" not in payload
    assert payload["chat_id"] == "999"
    assert "q-1234" in payload["text"]
    assert "<b>тег</b>" in payload["text"]
    assert "916" not in payload["text"]
    assert "a@b.ru" not in payload["text"]
    assert "7707083893" not in payload["text"]
    assert "[ТЕЛЕФОН]" in payload["text"]
    assert "[EMAIL]" in payload["text"]
    assert "[ИНН]" in payload["text"]


def test_ydb_resolve_credentials_uses_metadata_when_no_env_creds_set(monkeypatch):
    """CRITICAL #2: never fall back to AnonymousCredentials when env vars are unset."""
    import sys
    from types import ModuleType

    for key in (
        "YDB_SERVICE_ACCOUNT_KEY_FILE_CREDENTIALS",
        "YDB_ACCESS_TOKEN_CREDENTIALS",
        "YDB_USER",
        "YDB_ANONYMOUS_CREDENTIALS",
        "YDB_METADATA_CREDENTIALS",
        "YDB_OAUTH2_KEY_FILE",
    ):
        monkeypatch.delenv(key, raising=False)

    fake_ydb = ModuleType("ydb")
    fake_iam = ModuleType("ydb.iam")
    meta_sentinel = object()
    env_sentinel = object()
    fake_iam.MetadataUrlCredentials = MagicMock(return_value=meta_sentinel)
    fake_ydb.credentials_from_env_variables = MagicMock(return_value=env_sentinel)
    fake_ydb.iam = fake_iam
    monkeypatch.setitem(sys.modules, "ydb", fake_ydb)
    monkeypatch.setitem(sys.modules, "ydb.iam", fake_iam)

    assert YdbPublicStore._resolve_credentials(fake_ydb) is meta_sentinel
    fake_ydb.credentials_from_env_variables.assert_not_called()

    monkeypatch.setenv("YDB_METADATA_CREDENTIALS", "1")
    assert YdbPublicStore._resolve_credentials(fake_ydb) is env_sentinel


def test_create_public_store_fails_fast_when_require_ydb_without_config(tmp_path):
    with pytest.raises(RuntimeError, match="PUBLIC_REQUIRE_YDB"):
        create_public_store(
            ydb_endpoint="",
            ydb_database="",
            sqlite_path=tmp_path / "x.sqlite3",
            require_ydb=True,
        )


def test_estimate_query_cost_rub_penalizes_unpriced_and_unknown_usage():
    cost_unknown = estimate_query_cost_rub(
        {
            "llm_usage": [
                {"model": "deepseek/deepseek-v4.1-flash", "usage_unknown": True}
            ]
        },
        unpriced_call_rub=1.5,
        embedding_estimate_rub=0.08,
    )
    assert cost_unknown >= 1.58

    cost_unpriced = estimate_query_cost_rub(
        {
            "llm_usage": [
                {
                    "model": "unknown/new-model",
                    "prompt_tokens": 1000,
                    "completion_tokens": 200,
                }
            ]
        },
        unpriced_call_rub=1.5,
        embedding_estimate_rub=0.08,
    )
    assert cost_unpriced >= 1.58


def test_feedback_token_guard_and_sliding_window_limiter():
    guard = FeedbackTokenGuard("secret-key", ttl_sec=60)
    tok = guard.sign_query_id("abc-123", now=1000)
    assert (
        guard.verify_and_consume("forged.1000.0000000000000000", now=1010) == "invalid"
    )
    assert guard.verify_and_consume(tok, now=1100) == "expired"
    assert guard.verify_and_consume(tok, now=1010) == "ok"
    assert guard.verify_and_consume(tok, now=1015) == "duplicate"

    rl = SlidingWindowLimiter(max_events=2, window_sec=60.0)
    assert rl.allow(now=100.0) is True
    assert rl.allow(now=110.0) is True
    assert rl.allow(now=120.0) is False
    assert rl.allow(now=161.0) is True


# ── FastAPI TestClient contract tests ────────────────────────────────────────


def _make_client(
    tmp_path,
    *,
    invite_code: str = "beta-secret",
    daily_queries: int = 300,
    daily_rub: float = 200.0,
    pipeline=None,
    skip_startup_load: bool = True,
):
    store = SqlitePublicStore(tmp_path / "beta.sqlite3")
    cfg = PublicBetaSettings(
        _env_file=None,
        PUBLIC_INVITE_CODE=invite_code,
        PUBLIC_DAILY_QUERY_LIMIT=daily_queries,
        PUBLIC_DAILY_RUB_LIMIT=daily_rub,
        PUBLIC_SNAPSHOT_ID="build-x7y10jem",
        PUBLIC_SQLITE_PATH=str(tmp_path / "beta.sqlite3"),
        TG_BOT_TOKEN="",
        TG_ADMIN_CHAT_ID="",
    )
    app = create_public_app(
        beta_settings=cfg,
        counter_store=store,
        pipeline=pipeline,
        skip_startup_load=skip_startup_load,
    )
    return app, store


def test_disabled_swagger_and_legacy_endpoints_return_404(tmp_path):
    app, store = _make_client(tmp_path, pipeline=MagicMock())
    try:
        with TestClient(app) as client:
            assert client.get("/docs").status_code == 404
            assert client.get("/redoc").status_code == 404
            assert client.get("/openapi.json").status_code == 404
            assert (
                client.post("/retrieve", json={"question": "test"}).status_code == 404
            )
            assert client.post("/query", json={"question": "test"}).status_code == 404
    finally:
        store.close()


def test_health_config_and_corpus_endpoints(tmp_path):
    app, store = _make_client(tmp_path, pipeline=MagicMock())
    try:
        with TestClient(app) as client:
            assert client.get("/health/live").json() == {"status": "ok"}
            r_ready = client.get("/health/ready")
            assert r_ready.status_code == 200
            assert r_ready.json()["snapshot_id"] == "build-x7y10jem"

            cfg = client.get("/api/config").json()
            assert cfg["invite_required"] is True
            assert cfg["max_question_len"] == 600
            assert cfg["corpus_count"] == 26

            corpus = client.get("/api/corpus").json()
            assert corpus["count"] == 26
            assert len(corpus["documents"]) == 26
    finally:
        store.close()


def test_health_ready_and_query_return_503_when_warming_up(tmp_path):
    app, store = _make_client(tmp_path, pipeline=None, skip_startup_load=True)
    try:
        with TestClient(app) as client:
            assert client.get("/health/live").status_code == 200
            assert client.get("/health/ready").status_code == 503
            r = client.post(
                "/api/query",
                headers={"X-Invite-Code": "beta-secret"},
                json={"question": "Какой срок проведения инструктажа?"},
            )
            assert r.status_code == 503
    finally:
        store.close()


def test_query_auth_401_and_validation_422(tmp_path):
    app, store = _make_client(tmp_path, pipeline=MagicMock())
    try:
        with TestClient(app) as client:
            # Missing / wrong invite → 401
            assert (
                client.post(
                    "/api/query", json={"question": "Срок инструктажа по 2464?"}
                ).status_code
                == 401
            )
            assert (
                client.post(
                    "/api/query",
                    headers={"X-Invite-Code": "wrong"},
                    json={"question": "Срок инструктажа по 2464?"},
                ).status_code
                == 401
            )
            # Too short / too long → 422
            assert (
                client.post(
                    "/api/query",
                    headers={"X-Invite-Code": "beta-secret"},
                    json={"question": "ок"},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/query",
                    headers={"X-Invite-Code": "beta-secret"},
                    json={"question": "а" * 601},
                ).status_code
                == 422
            )
    finally:
        store.close()


def test_query_masks_pii_and_never_leaks_abstain_reason_or_file_not_found(tmp_path):
    fake_pipeline = MagicMock()
    captured_inputs = []

    def _invoke(state):
        captured_inputs.append(state["query"])
        if "погода" in state["query"]:
            return {
                "intent": "noise",
                "answer": "Я помогаю с вопросами ОТ и ПБ.",
                "abstain_reason": "INTERNAL_DOMAIN_GATE_SCORE_0.11",
                "llm_usage": [],
            }
        if "неизвестно" in state["query"]:
            return {
                "intent": "domain",
                "answer": "Не могу надёжно ответить по найденным документам.",
                "abstain_reason": "INTERNAL_SCORE_BELOW_0.50_SECRET",
                "llm_usage": [],
            }
        return {
            "intent": "domain",
            "answer": "По п. 14 ПП РФ № 2464 повторный инструктаж проводится не реже 1 раза в 6 месяцев.",
            "final_context": [
                {
                    "text": "14. Повторный инструктаж по охране труда проводится не реже одного раза в шесть месяцев.",
                    "metadata": {"source": "2464.md", "clause": "14"},
                },
                {
                    "text": "Error: File not found /app/source_docs/2464.pdf",
                    "metadata": {"source": "2464.md"},
                },
            ],
            "llm_usage": [
                {
                    "model": "deepseek/deepseek-v4.1-flash",
                    "prompt_tokens": 2000,
                    "completion_tokens": 300,
                }
            ],
        }

    fake_pipeline.invoke.side_effect = _invoke
    app, store = _make_client(tmp_path, pipeline=fake_pipeline)
    try:
        with TestClient(app) as client:
            headers = {"X-Invite-Code": "beta-secret"}
            r_ok = client.post(
                "/api/query",
                headers=headers,
                json={
                    "question": "Мой телефон +7 999 123-45-67, когда повторный инструктаж по 2464?"
                },
            )
            assert r_ok.status_code == 200
            body = r_ok.json()
            assert body["status"] == "answered"
            assert body["pii_masked"] is True
            assert "999" not in captured_inputs[0]
            assert "[ТЕЛЕФОН]" in captured_inputs[0]
            assert len(body["passages"]) == 1
            assert (
                "Постановление Правительства РФ от 24.12.2021 № 2464"
                in body["passages"][0]["doc_title"]
            )
            assert body["passages"][0]["section"] == "п. 14"
            assert "Error: File not found" not in str(body)

            # OOS query
            r_oos = client.post(
                "/api/query",
                headers=headers,
                json={"question": "Какая завтра погода в Москве?"},
            )
            assert r_oos.status_code == 200
            oos_body = r_oos.json()
            assert oos_body["status"] == "oos"
            assert "abstain_reason" not in oos_body
            assert "INTERNAL_DOMAIN_GATE" not in r_oos.text

            # Abstain query — abstain_reason must not leak
            r_abs = client.post(
                "/api/query",
                headers=headers,
                json={
                    "question": "Что говорит неизвестно какой документ про космодром?"
                },
            )
            assert r_abs.status_code == 200
            abs_body = r_abs.json()
            assert abs_body["status"] == "abstain"
            assert "abstain_reason" not in abs_body
            assert "INTERNAL_SCORE_BELOW" not in r_abs.text
    finally:
        store.close()


def test_query_returns_429_when_daily_limit_exhausted_including_oos(tmp_path):
    fake_pipeline = MagicMock()
    fake_pipeline.invoke.return_value = {
        "intent": "noise",
        "answer": "Вне тематики.",
        "abstain_reason": "domain_gate",
    }
    app, store = _make_client(tmp_path, pipeline=fake_pipeline, daily_queries=2)
    try:
        with TestClient(app) as client:
            headers = {"X-Invite-Code": "beta-secret"}
            assert (
                client.post(
                    "/api/query",
                    headers=headers,
                    json={"question": "Вопрос один про тест"},
                ).status_code
                == 200
            )
            assert (
                client.post(
                    "/api/query",
                    headers=headers,
                    json={"question": "Вопрос два про тест"},
                ).status_code
                == 200
            )
            r3 = client.post(
                "/api/query", headers=headers, json={"question": "Вопрос три про тест"}
            )
            assert r3.status_code == 429
            assert "лимит" in r3.json()["detail"].lower()
    finally:
        store.close()


def test_feedback_requires_signed_query_id_dedups_and_notifies_on_dislike(tmp_path):
    fake_pipeline = MagicMock()
    fake_pipeline.invoke.return_value = {
        "intent": "domain",
        "answer": "Ответ по п. 14.",
        "final_context": [],
    }
    app, store = _make_client(tmp_path, pipeline=fake_pipeline)
    try:
        with (
            patch(
                "public_api.notify_dislike_telegram", return_value=True
            ) as notify_spy,
            TestClient(app) as client,
        ):
            headers = {"X-Invite-Code": "beta-secret"}
            # Forged query_id rejected with 400
            r_forged = client.post(
                "/api/feedback",
                headers=headers,
                json={"query_id": "forged-id-1234", "verdict": -1},
            )
            assert r_forged.status_code == 400
            notify_spy.assert_not_called()

            # Obtain two real signed query_ids
            qid1 = client.post(
                "/api/query",
                headers=headers,
                json={"question": "Срок повторного инструктажа по 2464?"},
            ).json()["query_id"]
            qid2 = client.post(
                "/api/query",
                headers=headers,
                json={"question": "Срок вводного инструктажа по 2464?"},
            ).json()["query_id"]

            r_like = client.post(
                "/api/feedback",
                headers=headers,
                json={"query_id": qid1, "verdict": 1},
            )
            assert r_like.status_code == 200
            notify_spy.assert_not_called()

            # Duplicate feedback for same query_id → 409
            r_dup = client.post(
                "/api/feedback",
                headers=headers,
                json={"query_id": qid1, "verdict": -1},
            )
            assert r_dup.status_code == 409

            r_dis = client.post(
                "/api/feedback",
                headers=headers,
                json={
                    "query_id": qid2,
                    "verdict": -1,
                    "reason_tag": "Устаревшая редакция",
                    "comment": "Проверьте п. 14",
                },
            )
            assert r_dis.status_code == 200
            notify_spy.assert_called_once()
    finally:
        store.close()


def test_pipeline_exception_returns_json_503_and_keeps_reserve_charged(tmp_path):
    """CRITICAL #4 + HIGH #8: provider crash returns JSON 503 and preserves reserved RUB."""
    fake_pipeline = MagicMock()
    fake_pipeline.invoke.side_effect = RuntimeError("proxyapi 502 bad gateway")
    app, store = _make_client(tmp_path, pipeline=fake_pipeline, daily_rub=10.0)
    try:
        with TestClient(app) as client:
            r = client.post(
                "/api/query",
                headers={"X-Invite-Code": "beta-secret"},
                json={"question": "Какая периодичность медосмотра по 29н?"},
            )
            assert r.status_code == 503
            assert "сбой" in r.json()["detail"].lower()
            from src.public_beta import utc_day_str

            counters = store.get_daily_counters(utc_day_str())
            assert counters.queries == 1
            assert counters.cost_rub == pytest.approx(2.0)
    finally:
        store.close()


def test_static_public_ui_and_examples_served_without_external_cdn(tmp_path):
    app, store = _make_client(tmp_path, pipeline=MagicMock())
    try:
        with TestClient(app) as client:
            r_html = client.get("/")
            assert r_html.status_code == 200
            assert "DOMPurify" not in r_html.text or "purify.min.js" in r_html.text
            assert "http://" not in r_html.text
            assert "https://" not in r_html.text

            for asset in (
                "/static/public/styles.css",
                "/static/public/app.js",
                "/static/public/marked.min.js",
                "/static/public/purify.min.js",
            ):
                r = client.get(asset)
                assert r.status_code == 200, asset
                assert len(r.content) > 500

            r_ex = client.get("/static/public/examples.json")
            assert r_ex.status_code == 200
            examples = r_ex.json()
            assert len(examples) == 5
            for ex in examples:
                assert ex["question"]
                assert ex["answer"]
                assert len(ex["passages"]) >= 1
    finally:
        store.close()
