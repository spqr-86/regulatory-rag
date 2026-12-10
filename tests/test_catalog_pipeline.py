"""Unit tests for two-collection catalog indexing, snapshot readiness, cross_ref and rag_simple."""

from __future__ import annotations

import json
from collections import Counter
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

import index as index_mod
from src.indexing.snapshot import counter_digest, read_snapshot_report, record_digest
from src.v7.bridge import make_catalog_search_fn
from src.v7.config import v7_config
from src.v7.cross_ref import expand_cross_references
from src.v7.nodes.evaluate_complex import _merged_passages
from src.v7.nodes.rag_simple import rag_simple
from src.v7.runtime import V7Runtime


class _FakeBackend:
    """In-memory backend that records created collections by name."""

    def __init__(self, registry: dict[str, list[dict]]) -> None:
        self._registry = registry
        self._collection_name = "documents"

    def create(
        self,
        chunks: list[Document],
        *,
        path: str | None = None,
        collection_name: str | None = None,
    ):
        self._collection_name = collection_name or "documents"
        self._registry[self._collection_name] = [
            {"text": ch.page_content, "metadata": dict(ch.metadata)} for ch in chunks
        ]
        return self

    def count(self) -> int:
        return len(self._registry.get(self._collection_name, []))

    def iter_all_documents(self):
        yield from self._registry.get(self._collection_name, [])


class TestCatalogIndexingAndSnapshot:
    @pytest.mark.unit
    def test_index_splits_core_and_catalog_collections(self, tmp_path, monkeypatch):
        docs_dir = tmp_path / "source_docs"
        docs_dir.mkdir()
        (docs_dir / "rule.md").write_text(
            "1. Общее правило охраны труда для всех работников.", encoding="utf-8"
        )
        (docs_dir / "767н.md").write_text(
            "| № | Профессия | СИЗ |\n|---|---|---|\n| 1 | Слесарь-сборщик | Очки защитные |",
            encoding="utf-8",
        )

        active = tmp_path / "chroma_db"
        active.mkdir()
        registry: dict[str, list[dict]] = {}

        monkeypatch.setattr(index_mod.settings, "SOURCE_DOCS_PATH", str(docs_dir))
        monkeypatch.setattr(index_mod.settings, "CHROMA_DB_PATH", str(active))
        monkeypatch.setattr(index_mod.settings, "CORPUS_MANIFEST_PATH", "")
        monkeypatch.setattr(index_mod.settings, "EMBEDDING_MODEL_NAME", "test-embed")
        monkeypatch.setattr(index_mod.settings, "EMBEDDING_PROVIDER", "local")
        monkeypatch.setattr(
            index_mod,
            "get_vector_store_backend",
            lambda load_existing=False: _FakeBackend(registry),
        )

        class _StubProcessor:
            def process(self, paths, strict=True):
                out = []
                for p in paths:
                    name = p.split("/")[-1]
                    if name == "767н.md":
                        out.extend(
                            [
                                Document(
                                    page_content="Слесарь-сборщик: очки защитные",
                                    metadata={"source": name, "chunk_id": 0},
                                ),
                                Document(
                                    page_content="Электрогазосварщик: костюм сварщика",
                                    metadata={"source": name, "chunk_id": 1},
                                ),
                            ]
                        )
                    else:
                        out.append(
                            Document(
                                page_content="1. Общее правило охраны труда.",
                                metadata={"source": name, "chunk_id": 0},
                            )
                        )
                return out

        monkeypatch.setattr(index_mod, "DocumentProcessor", _StubProcessor)

        snapshot = index_mod.main()
        report = json.loads((snapshot / "snapshot-report.json").read_text("utf-8"))

        # Core collection has rule.md + 1 synthetic catalog_summary for 767н.md
        assert len(registry["documents"]) == 2
        roles_core = {r["metadata"].get("corpus_role") for r in registry["documents"]}
        assert "catalog_summary" in roles_core
        assert "catalog" not in roles_core

        # Catalog collection has both 767н.md chunks tagged corpus_role=catalog
        assert len(registry["catalogs"]) == 2
        assert all(
            r["metadata"].get("corpus_role") == "catalog" for r in registry["catalogs"]
        )

        # Report records validated catalogs metadata and excludes 767н.md from evidence structures
        assert report["catalogs"]["collection"] == "catalogs"
        assert report["catalogs"]["chunk_count"] == 2
        assert [d["source"] for d in report["catalogs"]["documents"]] == ["767н.md"]
        structure_bundle = json.loads(
            (snapshot / "evidence-structure.json").read_text("utf-8")
        )
        assert [d["source"] for d in structure_bundle["documents"]] == ["rule.md"]

        # Snapshot readiness validates BOTH collections cleanly
        emb = SimpleNamespace(model="test-embed")
        core_rep = read_snapshot_report(str(snapshot), "documents", emb)
        cat_rep = read_snapshot_report(str(snapshot), "catalogs", emb)
        assert core_rep is not None and core_rep.chunk_count == 2
        assert cat_rep is not None and cat_rep.chunk_count == 2
        assert cat_rep.collection == "catalogs"
        assert cat_rep.content_digest == report["catalogs"]["content_digest"]

        with pytest.raises(ValueError, match="collection"):
            read_snapshot_report(str(snapshot), "unknown_collection", emb)


class TestCatalogRetrievalIsolation:
    @pytest.mark.unit
    def test_cross_ref_skips_catalog_passages(self):
        backend = MagicMock()
        backend.get_by_filter.return_value = []
        bm25_fn = MagicMock(
            return_value=[
                {
                    "text": "Соседняя строка 767н",
                    "metadata": {"source": "767н.md", "chunk_id": 99},
                }
            ]
        )

        passages = [
            {
                "text": "Позиция 4562 Слесарь-сборщик согласно пункту 33: очки защитные",
                "score": 0.8,
                "metadata": {
                    "source": "767н.md",
                    "chunk_id": 10,
                    "corpus_role": "catalog",
                },
            }
        ]
        result = expand_cross_references(
            passages, backend, query="слесарь очки", bm25_fn=bm25_fn
        )
        assert len(result) == 1
        backend.get_by_filter.assert_not_called()

    @pytest.mark.unit
    def test_make_catalog_search_skips_non_catalog_queries(self):
        store = MagicMock()
        store.iter_all_documents.return_value = [
            {
                "text": "Слесарь-сборщик: очки защитные",
                "metadata": {"source": "767н.md", "chunk_id": 1},
            }
        ]
        cat_fn = make_catalog_search_fn(store)
        assert cat_fn("Плановое обучение по программам А и Б?") == []
        store.similarity_search_with_score.assert_not_called()

    @pytest.mark.unit
    def test_make_catalog_search_respects_top_k_and_tags_role(self):
        docs = [
            (
                Document(
                    page_content=f"Позиция {i}: Слесарь-сборщик очки защитные",
                    metadata={"source": "767н.md", "chunk_id": i},
                ),
                0.2 + i * 0.05,
            )
            for i in range(8)
        ]
        store = MagicMock()
        store.iter_all_documents.return_value = [
            {"text": d.page_content, "metadata": d.metadata} for d, _ in docs
        ]
        store.similarity_search_with_score.return_value = docs
        cat_fn = make_catalog_search_fn(store)

        res = cat_fn("Какие СИЗ положены слесарю-сборщику по 767н?", top_k=3)
        assert len(res) == 3
        assert all(p["metadata"]["corpus_role"] == "catalog" for p in res)
        assert all(p["catalog"] is True for p in res)

    @pytest.mark.unit
    def test_rag_simple_appends_bounded_catalog_passages(self):
        core_doc = {
            "text": "33. Очки защитные могут выдаваться как дежурные СИЗ.",
            "score": 0.65,
            "vector_score": 0.65,
            "doc_id": "766н.md",
            "chunk_id": 69,
            "metadata": {"source": "766н.md", "chunk_id": 69},
        }
        cat_docs = [
            {
                "text": f"Строка каталога {i}",
                "score": 0.80,
                "vector_score": 0.80,
                "doc_id": "767н.md",
                "chunk_id": i,
                "metadata": {
                    "source": "767н.md",
                    "chunk_id": i,
                    "corpus_role": "catalog",
                },
            }
            for i in range(6)
        ]
        deps = V7Runtime(
            vector_search=lambda **kw: [core_doc],
            bm25_search=lambda **kw: [core_doc],
            catalog_search=lambda **kw: cat_docs,
        )
        state = {
            "query": "Какие СИЗ положены слесарю-сборщику по 767н?",
            "active_query": "Какие СИЗ положены слесарю-сборщику по 767н?",
            "retrieval_id": "rid-1",
            "plan": {
                "top_k": 12,
                "threshold": 0.5,
                "min_passages": 1,
                "min_keyword_overlap": 0.0,
                "min_keyword_overlap_original": 0.0,
                "max_single_doc_ratio": 1.0,
                "borderline_threshold": 0.35,
            },
        }
        out = rag_simple(state, dependencies=deps)
        attempt = out["retrieval_attempts"][0]
        cat_returned = [
            p
            for p in attempt["passages"]
            if p["metadata"].get("corpus_role") == "catalog"
        ]
        assert len(cat_returned) == v7_config.CATALOG_TOP_K
        assert attempt["passages"][0]["doc_id"] == "766н.md"
        assert attempt["top_score"] == pytest.approx(0.80)

    @pytest.mark.unit
    def test_evaluate_complex_preserves_catalog_anchors(self):
        core = [
            {
                "text": f"core {i}",
                "score": 0.7,
                "doc_id": "766н.md",
                "chunk_id": i,
                "metadata": {"source": "766н.md", "chunk_id": i},
            }
            for i in range(v7_config.SIMPLE_TOP_K)
        ]
        cat = {
            "text": "Позиция 4562: Слесарь-сборщик",
            "score": 0.8,
            "doc_id": "767н.md",
            "chunk_id": 100,
            "metadata": {
                "source": "767н.md",
                "chunk_id": 100,
                "corpus_role": "catalog",
            },
        }
        complex_doc = {
            "text": "complex extra",
            "score": 0.9,
            "rerank_score": 0.9,
            "doc_id": "тк рф.pdf",
            "chunk_id": 5,
            "metadata": {"source": "тк рф.pdf", "chunk_id": 5},
        }
        state = {
            "fallback_snapshot": {"passages": core + [cat]},
            "retrieval_attempts": [{"stage": "complex", "passages": [complex_doc]}],
        }
        merged = _merged_passages(state, {"mmr_lambda": 0.7})
        assert any(p["metadata"].get("corpus_role") == "catalog" for p in merged)
        assert any(p["doc_id"] == "тк рф.pdf" for p in merged)


def test_snapshot_report_rejects_missing_catalog_section(tmp_path):
    records = Counter([record_digest("doc", {"source": "a.md"})])
    report = {
        "schema_version": 2,
        "status": "validated",
        "snapshot_path": str(tmp_path),
        "collection": "documents",
        "chunk_count": 1,
        "content_digest": counter_digest(records),
        "embedding": {"provider": "local", "model": "test-embed"},
    }
    (tmp_path / "snapshot-report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="collection"):
        read_snapshot_report(
            str(tmp_path), "catalogs", SimpleNamespace(model="test-embed")
        )
