"""Evidence preparation must preserve missing conditions before relevance scoring."""

# ANCHOR: recorded long article/boundary + table/oversize mutations → no silent loss.
import copy
import json
from pathlib import Path

import pytest

from scripts.build_parent_sidecar import build_entry
from src.indexing.parent_context import ParentSidecar, StoredNorm
from src.indexing.parent_evidence import (
    DocumentTitle,
    build_evidence,
    extract_document_title,
)
from src.indexing.parents.norms import Norm


def recorded_case(index):
    data = json.loads(
        (
            Path(__file__).parent / "fixtures/parent_full_norm_regressions.json"
        ).read_text()
    )
    passage = data["passages"][index]
    source = passage["metadata"]["source"]
    norms = [
        Norm(**{**n, "paragraphs": tuple(n["paragraphs"])})
        for n in data["norms"].values()
        if n["doc"] == source
    ]
    anchor = next(n for n in norms if n.number == ("15" if index == 0 else "9"))
    entry = build_entry(
        {**passage["metadata"], "chroma:document": passage["text"]},
        norms,
        anchor,
        "snapshot",
    )
    sidecar = ParentSidecar(
        version=3,
        snapshot_sha256="snapshot",
        source_sha256={source: "source-hash"},
        entries={source: {str(passage["chunk_id"]): entry}},
        norms={
            source: {
                n.id: StoredNorm(kind=n.kind, number=n.number, text=n.text)
                for n in norms
            }
        },
    )
    title = (
        "Федеральный закон № 426-ФЗ «О специальной оценке условий труда»"
        if index
        else "Постановление № 2464 «Об обучении по охране труда»"
    )
    return (
        passage,
        sidecar,
        {source: DocumentTitle(title=title, source_sha256="source-hash")},
    )


def test_full_article_has_part_two_real_title_and_merged_child_provenance():
    passage, sidecar, titles = recorded_case(1)
    original = copy.deepcopy(passage)
    result = build_evidence([passage, passage], sidecar, titles=titles)
    parents = [p for p in result if p["metadata"].get("parent_id")]
    assert len(parents) == 1
    parent = parents[0]
    assert "Состав и порядок деятельности комиссии утверждаются" in parent["text"]
    assert parent["metadata"]["parent_complete"] is True
    assert parent["metadata"]["selector_eligible"] is True
    assert "Статья 9. Подготовка" in parent["metadata"]["heading_path"]
    assert "О специальной оценке" in parent["metadata"]["document_title"]
    assert parent["metadata"]["child_chunk_ids"] == [passage["chunk_id"]]
    assert "part" not in parent["metadata"]
    assert passage == original


def test_boundary_keeps_original_and_all_linked_conditions():
    passage, sidecar, titles = recorded_case(0)
    result = build_evidence([passage], sidecar, titles=titles)
    assert any(p["text"] == passage["text"] for p in result)
    assert {p["metadata"].get("clause") for p in result} >= {"15", "16", "17"}
    assert any("решением работодателя" in p["text"] for p in result)
    assert all(
        p["metadata"]["parent_complete"]
        for p in result
        if p["metadata"].get("parent_id")
    )


def test_oversize_norm_keeps_last_exception_and_cannot_be_filtered():
    passage, sidecar, titles = recorded_case(1)
    source = passage["metadata"]["source"]
    pid, norm = next(iter(sidecar.norms[source].items()))
    # Keep every original byte, including a new exception beyond the API-unit cap.
    text = norm.text + "\n" + "Длинное условие. " * 2000 + "\nИсключение в конце нормы."
    norms = {source: {pid: norm.model_copy(update={"text": text})}}
    sidecar = sidecar.model_copy(update={"norms": norms})
    parent = next(
        p
        for p in build_evidence([passage], sidecar, titles=titles)
        if p["metadata"].get("parent_id")
    )
    assert parent["text"] == text
    assert parent["metadata"]["selector_eligible"] is False
    assert "oversize" in parent["metadata"]["selector_keep_reasons"]


def test_table_retains_indexed_headers_and_empty_cells():
    passage, sidecar, titles = recorded_case(1)
    table = copy.deepcopy(passage)
    table["text"] = (
        "| Фактор | Периодичность |\n|---|---|\n| 1.53 | [значение не указано] |"
    )
    table["metadata"].update(element_type="table", table_row_id="row-1")
    result = build_evidence([table], sidecar, titles=titles)
    assert len(result) == 1  # Changed indexed evidence must not load a stale parent.
    assert result[0]["text"] == table["text"]
    assert not result[0]["metadata"]["selector_eligible"]
    assert "table" in result[0]["metadata"]["selector_keep_reasons"]


def test_legacy_unknown_and_stale_inputs_stay_visible_without_false_completeness():
    passage, sidecar, titles = recorded_case(1)
    changed = {**passage, "text": passage["text"] + " Новое условие."}
    for s, p in (
        (sidecar.model_copy(update={"version": 2}), passage),
        (sidecar.model_copy(update={"entries": {}}), passage),
        (sidecar, changed),
    ):
        result = build_evidence([p], s, titles=titles)
        assert len(result) == 1 and result[0]["text"] == p["text"]
        assert result[0]["metadata"]["parent_complete"] is False
        assert not result[0]["metadata"]["selector_eligible"]


def test_title_is_source_bound_and_unknown_title_is_not_a_child_heading():
    passage, sidecar, titles = recorded_case(1)
    source = passage["metadata"]["source"]
    titles[source] = titles[source].model_copy(update={"source_sha256": "changed"})
    with pytest.raises(ValueError, match="title.*source"):
        build_evidence([passage], sidecar, titles=titles)
    result = build_evidence([passage], sidecar)
    assert all(p["metadata"]["document_title"] == source for p in result)
    assert all(
        "missing_document_title" in p["metadata"]["selector_keep_reasons"]
        for p in result
    )


def test_document_title_extraction_stops_before_body_and_keeps_pdf_scope():
    assert (
        extract_document_title("# Приказ № 1 «О порядке работы»\n\n## Раздел\nТекст")
        == "Приказ № 1 «О порядке работы»"
    )
    pdf = "Документ предоставлен КонсультантПлюс\n28 декабря 2013 года\nN 426-ФЗ\nРОССИЙСКАЯ ФЕДЕРАЦИЯ\nФЕДЕРАЛЬНЫЙ ЗАКОН\nО СПЕЦИАЛЬНОЙ ОЦЕНКЕ УСЛОВИЙ ТРУДА\nПринят\nГосударственной Думой\nСтатья 1. Не название"
    title = extract_document_title(pdf)
    assert "426-ФЗ" in title and "О СПЕЦИАЛЬНОЙ ОЦЕНКЕ" in title
    assert "КонсультантПлюс" not in title and "Статья 1" not in title
    assert extract_document_title("Статья 9. Подготовка\n1. В состав комиссии") is None


def test_explicit_article_extract_gets_its_own_title_without_claiming_whole_law():
    text = "Статья 5.27.1. Нарушение требований охраны труда,\nсодержащихся в федеральных законах\n(введена Федеральным законом от 28.12.2013 N 421-ФЗ)\n1. Нарушение работодателем"
    title = extract_document_title(text, allow_fragment=True)
    assert (
        title
        == "Статья 5.27.1. Нарушение требований охраны труда, содержащихся в федеральных законах"
    )


def test_duplicate_parent_preserves_table_bypass_independent_of_child_order():
    passage, sidecar, titles = recorded_case(1)
    source = passage["metadata"]["source"]
    entry = sidecar.entries[source][str(passage["chunk_id"])]
    table = copy.deepcopy(passage)
    table["chunk_id"] = 999
    table["metadata"].update(element_type="table", table_row_id="r1")
    from src.indexing.parent_rule import metadata_hash

    table_entry = entry.model_copy(
        update={
            "rule": entry.rule.model_copy(
                update={"metadata_sha256": metadata_hash(table["metadata"])}
            )
        }
    )
    sidecar = sidecar.model_copy(
        update={
            "entries": {source: {str(passage["chunk_id"]): entry, "999": table_entry}}
        }
    )
    for pair in ([passage, table], [table, passage]):
        parents = [
            p
            for p in build_evidence(pair, sidecar, titles=titles)
            if p["metadata"].get("parent_id")
        ]
        assert len(parents) == 1
        assert not parents[0]["metadata"]["selector_eligible"]
        assert set(parents[0]["metadata"]["child_chunk_ids"]) == {
            passage["chunk_id"],
            999,
        }


def test_preparation_issues_disable_filtering_even_when_parent_text_fits():
    passage, sidecar, titles = recorded_case(1)
    source = passage["metadata"]["source"]
    pid = sidecar.entries[source][str(passage["chunk_id"])].parent_id
    sidecar = ParentSidecar.model_validate(
        {
            **sidecar.model_dump(),
            "norm_structure_issues": {source: {pid: ["unrecognized_legal_structure"]}},
        }
    )
    parent = next(
        p
        for p in build_evidence([passage], sidecar, titles=titles)
        if p["metadata"].get("parent_id")
    )
    assert not parent["metadata"]["selector_eligible"]
    assert "unrecognized_legal_structure" in parent["metadata"]["selector_keep_reasons"]
