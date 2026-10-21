"""Recorded boundary/long-article regressions from the eight-case parent pilot."""

# ANCHOR: real G005/G079 chunks and source units → complete, source-bound parent reads.
import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts.build_parent_sidecar import build_entry
from src.indexing.parent_context import (
    ParentSidecar,
    StoredNorm,
    read_parent_texts,
    replace_from_sidecar,
)
from src.indexing.parents.norms import Norm


@pytest.fixture
def recorded():
    return json.loads(
        (
            Path(__file__).parent / "fixtures/parent_full_norm_regressions.json"
        ).read_text()
    )


def prepared(recorded, index):
    passage = recorded["passages"][index]
    source = passage["metadata"]["source"]
    norms = [
        Norm(**{**n, "paragraphs": tuple(n["paragraphs"])})
        for n in recorded["norms"].values()
        if n["doc"] == source
    ]
    anchor = next(n for n in norms if n.number == ("15" if index == 0 else "9"))
    meta = {**passage["metadata"], "chroma:document": passage["text"]}
    entry = build_entry(meta, norms, anchor, "test-snapshot")
    sidecar = ParentSidecar(
        version=3,
        snapshot_sha256="test-snapshot",
        entries={source: {str(passage["chunk_id"]): entry}},
        norms={
            source: {
                n.id: StoredNorm(kind=n.kind, number=n.number, text=n.text)
                for n in norms
            }
        },
    )
    return passage, sidecar, entry


def test_boundary_links_both_real_items_and_preserves_original(recorded):
    passage, sidecar, entry = prepared(recorded, 0)
    before = copy.deepcopy(passage)
    assert [entry.parent_id, *(p.parent_id for p in entry.related_parents)] == [
        "2464.md::item:15:20",
        "2464.md::item:16:21",
        "2464.md::item:17:22",
    ]
    result = replace_from_sidecar([passage], sidecar)
    assert result[0] == passage
    assert any(
        p["metadata"].get("clause") == "16" and "перерывом в работе" in p["text"]
        for p in result
    )
    assert passage == before
    reads = read_parent_texts(sidecar, "2464.md", "40")
    assert len(reads) == 3 and all(r.complete for r in reads)
    assert any(r.number == "16" and "решением работодателя" in r.text for r in reads)


def test_full_article_read_contains_missing_part_two(recorded):
    passage, sidecar, entry = prepared(recorded, 1)
    assert len(entry.text) <= 3000 and "2. В состав комиссии" not in entry.text
    reads = read_parent_texts(
        sidecar, passage["metadata"]["source"], str(passage["chunk_id"])
    )
    assert len(reads) == 1
    assert reads[0].complete and len(reads[0].text) > 3000
    assert "Состав и порядок деятельности комиссии утверждаются" in reads[0].text


def test_bounded_read_and_legacy_window_never_claim_completeness(recorded):
    passage, sidecar, entry = prepared(recorded, 1)
    read = read_parent_texts(
        sidecar, passage["metadata"]["source"], str(passage["chunk_id"]), max_chars=500
    )[0]
    assert (
        not read.complete
        and len(read.text) <= 500
        and read.reason == "full_norm_exceeds_limit"
    )
    legacy = ParentSidecar(
        version=2, snapshot_sha256="test-snapshot", entries=sidecar.entries
    )
    read = read_parent_texts(
        legacy, passage["metadata"]["source"], str(passage["chunk_id"])
    )[0]
    assert not read.complete and read.reason == "legacy_window_only"
    assert read_parent_texts(sidecar, "other-source", "72") == ()


def test_v3_rejects_dangling_parent_and_wrong_snapshot(recorded):
    _, sidecar, _ = prepared(recorded, 0)
    data = json.loads(sidecar.model_dump_json())
    del data["norms"]["2464.md"]["2464.md::item:16:21"]
    with pytest.raises(ValidationError):
        ParentSidecar.model_validate(data)
    data = json.loads(sidecar.model_dump_json())
    data["snapshot_sha256"] = "another-snapshot"
    with pytest.raises(ValidationError):
        ParentSidecar.model_validate(data)


def test_inline_reference_is_not_a_second_parent(recorded):
    passage, sidecar, entry = prepared(recorded, 0)
    norms = [
        Norm(**{**n, "paragraphs": tuple(n["paragraphs"])})
        for n in recorded["norms"].values()
        if n["doc"] == "2464.md"
    ]
    first = norms[0]
    meta = {
        **passage["metadata"],
        "chroma:document": first.text + " См. пункт 16 настоящих Правил.",
    }
    entry = build_entry(meta, norms, first, "test-snapshot")
    assert not entry.related_parents


def test_react_reader_gets_item16_and_full_article9(recorded):
    from eval.parent_react_probe import expand_requested

    for index in (0, 1):
        passage, sidecar, _ = prepared(recorded, index)
        result, events = expand_requested([passage], [1], sidecar)
        assert result[0] == passage
        assert all(e.get("complete") for e in events if e["status"] == "loaded")
        if index == 0:
            assert any("решением работодателя" in p["text"] for p in result[1:])
        else:
            parent = result[-1]
            assert (
                "Состав и порядок деятельности комиссии утверждаются" in parent["text"]
            )
            assert parent["metadata"]["article"] == "9"
            assert "part" not in parent["metadata"]
            from src.v7.context_format import format_generation_context

            assert "Полнота: полная норма" in format_generation_context([parent])


def test_v3_keeps_unpreserved_single_child(recorded):
    passage, sidecar, entry = prepared(recorded, 0)
    legacy_entry = entry.model_copy(update={"related_parents": []})
    sidecar = sidecar.model_copy(update={"entries": {"2464.md": {"40": legacy_entry}}})
    assert replace_from_sidecar([passage], sidecar)[0] == passage


def test_enriched_child_survives_a_precomputed_preservation_flag(recorded):
    passage, sidecar, _ = prepared(recorded, 1)
    enriched = {
        **passage,
        "text": passage["text"] + "\nДополнительный проверенный контекст таблицы.",
    }
    assert replace_from_sidecar([enriched], sidecar)[0] == enriched


def test_react_does_not_call_undelivered_norm_complete(recorded):
    from eval.parent_react_probe import expand_requested

    passage, sidecar, _ = prepared(recorded, 1)
    result, events = expand_requested([passage], [1, 999], sidecar, max_passages=1)
    assert result == [passage]
    assert [e["status"] for e in events] == ["budget_exceeded", "unknown_fragment"]
    assert not any(e.get("complete") for e in events)
