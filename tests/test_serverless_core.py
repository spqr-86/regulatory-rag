"""Unit tests for Step 1 serverless core fixes (portability, caching, prebuilt artifacts, fallback)."""

# ANCHOR: offline unit coverage for snapshot portability, snapshot_hash LRU,
# gzip-JSON BM25 artifacts, corpus_centroid.npy fast-load, ProxyAPI transport
# overrides, visual_proof toggle, and transient-error generation fallback.

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pytestmark = pytest.mark.unit


# ── 1. Snapshot portability ──────────────────────────────────────────────────


def test_relocated_snapshot_with_same_dirname_loads(tmp_path):
    from src.indexing.snapshot import counter_digest, record_digest
    from src.indexing.vector_store import load_bound_vector_store

    snap_dir = tmp_path / "container" / "build-x7y10jem"
    snap_dir.mkdir(parents=True)
    metadata = {"source": "a.md", "chunk_id": 0}
    digest = counter_digest(Counter([record_digest("norm", metadata)]))
    report = {
        "schema_version": 2,
        "status": "validated",
        "snapshot_path": "/home/petr/original/chroma_db.snapshots/build-x7y10jem",
        "collection": "documents",
        "chunk_count": 1,
        "content_digest": digest,
        "embedding": {"provider": "openai", "model": "text-embedding-3-small"},
    }
    (snap_dir / "snapshot-report.json").write_text(json.dumps(report), encoding="utf-8")

    with patch("src.indexing.vector_store.Chroma") as chroma:
        chroma.return_value._collection.count.return_value = 1
        chroma.return_value.get.return_value = {
            "documents": ["norm"],
            "metadatas": [metadata],
        }
        store = load_bound_vector_store(
            path=str(snap_dir),
            collection="documents",
            embeddings=MagicMock(model="openai/text-embedding-3-small"),
        )
    assert store is chroma.return_value


def test_relocated_snapshot_with_different_dirname_rejected(tmp_path):
    from src.indexing.snapshot import read_snapshot_report

    snap_dir = tmp_path / "wrong-snapshot-name"
    snap_dir.mkdir(parents=True)
    report = {
        "schema_version": 2,
        "status": "validated",
        "snapshot_path": "/orig/build-x7y10jem",
        "collection": "documents",
        "chunk_count": 1,
        "content_digest": "a" * 64,
        "embedding": {"provider": "openai", "model": "text-embedding-3-small"},
    }
    (snap_dir / "snapshot-report.json").write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="Snapshot path or collection"):
        read_snapshot_report(
            str(snap_dir),
            "documents",
            MagicMock(model="text-embedding-3-small"),
        )


# ── 2. Cached snapshot_hash ──────────────────────────────────────────────────


def test_snapshot_hash_cached_until_sqlite_file_changes(tmp_path):
    from src.indexing import parent_context as pc

    db_path = tmp_path / "chroma.sqlite3"
    with sqlite3.connect(db_path) as con:
        con.execute(
            "create table embedding_metadata (id integer, key text, string_value text, int_value integer)"
        )
        con.executemany(
            "insert into embedding_metadata values (1, ?, ?, null)",
            [("source", "2464.md"), ("chunk_id", "0"), ("chroma:document", "v1")],
        )

    pc.snapshot_hash_cache_clear()
    real_connect = sqlite3.connect
    calls = 0

    def counting_connect(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_connect(*args, **kwargs)

    with patch.object(pc.sqlite3, "connect", side_effect=counting_connect):
        h1 = pc.snapshot_hash(tmp_path)
        h2 = pc.snapshot_hash(tmp_path)
        assert h1 == h2
        assert calls == 1

    # Mutate SQLite content → file revision changes → cache misses and recomputes.
    with sqlite3.connect(db_path) as con:
        con.execute(
            "update embedding_metadata set string_value='v2 updated text' where key='chroma:document'"
        )
    h3 = pc.snapshot_hash(tmp_path)
    assert h3 != h1


# ── 3. Prebuilt BM25 (gzip-JSON, no pickle) ──────────────────────────────────


def test_prebuilt_bm25_matches_live_index_and_validates_invariants(tmp_path):
    from src.v7.nlp_core import BM25Index, load_prebuilt_bm25, save_prebuilt_bm25

    passages = [
        {
            "text": "Работодатель обязан проводить инструктаж по охране труда.",
            "metadata": {"source": "2464.md", "chunk_id": 1},
        },
        {
            "text": "Пожарная безопасность зданий и сооружений регулируется законом.",
            "metadata": {"source": "123-ФЗ.md", "chunk_id": 2},
        },
    ]
    artifact = tmp_path / "bm25_prebuilt.json.gz"
    info = save_prebuilt_bm25(passages, artifact, collection="documents")
    assert info["doc_count"] == 2
    assert artifact.is_file()

    loaded = load_prebuilt_bm25(
        artifact, expected_collection="documents", expected_doc_count=2
    )
    assert loaded is not None
    live = BM25Index(passages)
    assert loaded.search("инструктаж охрана труда", top_k=2) == live.search(
        "инструктаж охрана труда", top_k=2
    )

    # Mismatched count or collection must fail closed (return None so caller falls back).
    assert (
        load_prebuilt_bm25(
            artifact, expected_collection="documents", expected_doc_count=99
        )
        is None
    )
    assert (
        load_prebuilt_bm25(
            artifact, expected_collection="catalogs", expected_doc_count=2
        )
        is None
    )


# ── 4. Prebuilt corpus_centroid.npy ──────────────────────────────────────────


def test_domain_gate_loads_prebuilt_centroid_without_opening_chroma(
    tmp_path, monkeypatch
):
    from src.v7 import domain_gate as dg

    centroids = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    np.save(tmp_path / dg.CORPUS_CENTROID_FILENAME, centroids)
    monkeypatch.setattr(dg.settings, "CHROMA_DB_PATH", str(tmp_path))
    dg.invalidate_corpus_centroid_cache()

    with patch.object(
        dg, "load_vector_store", side_effect=AssertionError("must not load chroma")
    ):
        loaded = dg.get_corpus_centroid()
        assert loaded is not None
        assert np.allclose(loaded, centroids)
        assert dg.is_in_domain([0.99, 0.01, 0.0], threshold=0.5) is True
        assert dg.is_in_domain([0.0, 0.0, 1.0], threshold=0.5) is False

    dg.invalidate_corpus_centroid_cache()


# ── 5. Visual proof toggle ───────────────────────────────────────────────────


def test_build_full_v7_runtime_disables_visual_proof_when_requested():
    from src.v7.bridge import build_full_v7_runtime

    fake_store = MagicMock()
    fake_store.get.return_value = {"documents": [], "metadatas": []}

    with patch("src.v7.bridge.make_visual_proof_fn") as vp_spy:
        runtime = build_full_v7_runtime(
            fake_store, llm_provider=None, enable_visual_proof=False
        )
    vp_spy.assert_not_called()
    assert runtime.visual_proof is None


# ── 6. Transport overrides, pricing, fallback factory ────────────────────────


def test_pricing_includes_openai_prefixed_gpt4o_mini():
    from src.pricing import price_for

    assert price_for("openai/gpt-4o-mini") == {"input": 0.15, "output": 0.60}


def test_llm_and_embedding_factories_respect_custom_base_url_timeout_and_retries(
    monkeypatch,
):
    import src.infra.llm_factory as lf

    chat_spy = MagicMock(name="_OpenRouterChat")
    emb_spy = MagicMock(name="OpenAIEmbeddings")
    monkeypatch.setattr(lf, "_OpenRouterChat", chat_spy)
    monkeypatch.setattr(lf, "OpenAIEmbeddings", emb_spy)
    monkeypatch.setattr(lf.settings, "REQUEST_TIMEOUT", 35.0)
    monkeypatch.setattr(lf.settings, "LLM_MAX_RETRIES", 1)
    monkeypatch.setattr(
        lf.settings, "LLM_BASE_URL", "https://api.proxyapi.ru/openrouter/v1"
    )
    monkeypatch.setattr(lf.settings, "LLM_API_KEY_ENV", "PROXYAPI_API_KEY")
    monkeypatch.setattr(
        lf.settings, "EMBEDDING_BASE_URL", "https://api.proxyapi.ru/openai/v1"
    )
    monkeypatch.setattr(lf.settings, "EMBEDDING_API_KEY_ENV", "PROXYAPI_API_KEY")
    monkeypatch.setattr(lf.settings, "EMBEDDING_PROVIDER", "openai")
    monkeypatch.setattr(lf.settings, "EMBEDDING_MODEL_NAME", "text-embedding-3-small")
    monkeypatch.setenv("PROXYAPI_API_KEY", "proxy-secret")

    lf._create_openrouter_llm(model_name="deepseek/deepseek-v4.1-flash")
    assert (
        chat_spy.call_args.kwargs["base_url"] == "https://api.proxyapi.ru/openrouter/v1"
    )
    assert chat_spy.call_args.kwargs["api_key"] == "proxy-secret"
    assert chat_spy.call_args.kwargs["timeout"] == 35.0
    assert chat_spy.call_args.kwargs["max_retries"] == 1

    lf.get_embedding_model()
    assert emb_spy.call_args.kwargs["base_url"] == "https://api.proxyapi.ru/openai/v1"
    assert emb_spy.call_args.kwargs["api_key"] == "proxy-secret"
    assert emb_spy.call_args.kwargs["request_timeout"] == 35.0
    assert emb_spy.call_args.kwargs["max_retries"] == 1
    assert emb_spy.call_args.kwargs["check_embedding_ctx_length"] is False


# ── 7. Transient fallback in make_generate_fn ────────────────────────────────


class _StatusError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def _ok_response(text: str = "Ответ по норме п. 10."):
    return SimpleNamespace(
        content=text,
        usage_metadata={"input_tokens": 100, "output_tokens": 40},
        response_metadata={"finish_reason": "stop"},
    )


@pytest.mark.parametrize(
    "err", [TimeoutError("timed out"), _StatusError(429), _StatusError(503)]
)
def test_make_generate_fn_uses_fallback_once_on_transient_error(err):
    from src.v7.bridge import make_generate_fn
    from src.v7.usage import unpack

    primary = MagicMock(spec=["invoke", "model_name"])
    primary.model_name = "deepseek/deepseek-v4.1-flash"
    primary.invoke.side_effect = err

    fallback = MagicMock(spec=["invoke", "model_name"])
    fallback.model_name = "openai/gpt-4o-mini"
    fallback.invoke.return_value = _ok_response()

    fn = make_generate_fn(primary, fallback_llm=fallback)
    answer, usages = unpack(fn("вопрос", "вопрос", [{"text": "Норма", "metadata": {}}]))

    assert answer == "Ответ по норме п. 10."
    assert primary.invoke.call_count == 1
    assert fallback.invoke.call_count == 1
    assert len(usages) == 2
    assert usages[0]["model"] == "deepseek/deepseek-v4.1-flash"
    assert usages[0]["generation_failed"] is True
    assert usages[1]["model"] == "openai/gpt-4o-mini"
    assert usages[1]["prompt_tokens"] == 100
    assert usages[1]["completion_tokens"] == 40
    assert not usages[1].get("generation_failed")


def test_make_generate_fn_does_not_fallback_on_400_client_error():
    from src.v7.bridge import make_generate_fn

    primary = MagicMock(spec=["invoke", "model_name"])
    primary.model_name = "deepseek/deepseek-v4.1-flash"
    primary.invoke.side_effect = _StatusError(400)

    fallback = MagicMock(spec=["invoke", "model_name"])
    fallback.model_name = "openai/gpt-4o-mini"

    fn = make_generate_fn(primary, fallback_llm=fallback)
    _, usage = fn("вопрос", "вопрос", [{"text": "Норма", "metadata": {}}])

    assert usage["generation_failed"] is True
    fallback.invoke.assert_not_called()


# ── 8. warmup_runtime ────────────────────────────────────────────────────────


def test_warmup_runtime_invokes_reranker_and_domain_gate(tmp_path, monkeypatch):
    from src.v7 import domain_gate as dg
    from src.v7.bridge import warmup_runtime
    from src.v7.config import v7_config
    from src.v7.runtime import V7Runtime

    np.save(
        tmp_path / dg.CORPUS_CENTROID_FILENAME,
        np.array([1.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(dg.settings, "CHROMA_DB_PATH", str(tmp_path))
    monkeypatch.setattr(v7_config, "DOMAIN_GATE_THRESHOLD", 0.32)
    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_ENABLE", False)
    dg.invalidate_corpus_centroid_cache()

    rerank_spy = MagicMock(return_value=[{"text": "прогрев модели"}])
    rt = V7Runtime(
        vector_search=MagicMock(),
        bm25_search=MagicMock(),
        rerank=rerank_spy,
    )
    timings = warmup_runtime(rt)

    assert "domain_centroid_s" in timings
    assert "reranker_s" in timings
    rerank_spy.assert_called_once()
    dg.invalidate_corpus_centroid_cache()
