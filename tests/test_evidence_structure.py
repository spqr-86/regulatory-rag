"""Automatic source preparation must expose boundaries and never discard tails."""

# ANCHOR: long legal conditions + Markdown tables + unknown PDF-like text →
# exact source offsets, explicit unresolved cases, and per-document readiness.
import hashlib
import json

import pytest

from src.indexing.evidence_structure import (
    build_document_structure,
    split_structure,
    write_structure_bundle,
)


def reconstructed(text, parts):
    assert parts[0].start == 0 and parts[-1].end == len(text)
    assert all(a.end == b.start for a, b in zip(parts, parts[1:]))
    return "".join(text[p.start : p.end] for p in parts)


def test_long_article_parts_keep_all_conditions_and_together_group():
    text = (
        "Статья 18. Обязанности\n1. Право:\n"
        + "а) Условие.\n" * 90
        + "2. Обязанность:\n"
        + "б) Дополнительное условие.\n" * 60
        + "За исключением предусмотренного пунктом 1 случая.\n"
    )
    parts = split_structure(text, "article", max_chars=2200)
    assert reconstructed(text, parts) == text
    assert len(parts) == 3
    assert [p.number for p in parts] == ["", "1", "2"]
    assert all(p.keep_together for p in parts)
    assert all(p.end - p.start + len(p.context) <= 2200 for p in parts)
    assert "За исключением" in text[parts[-1].start : parts[-1].end]
    assert "Статья 18" in parts[-1].context


def test_table_rows_repeat_columns_and_group_label_without_merging_rows():
    text = "Перечень работ\n| Группа | Требование |\n|---|---|\n| Высота | Страховка |\n| | За исключением ограждённых площадок |\nПримечание: применяется к работам выше 1,8 м.\n"
    parts = split_structure(text, "appendix", max_chars=100)
    assert reconstructed(text, parts) == text
    rows = [p for p in parts if p.kind == "table_row"]
    assert len(rows) == 2
    assert all("Группа | Требование" in p.context for p in rows)
    assert "Высота" in rows[1].context
    assert all(p.headers_known for p in rows)
    assert "Примечание:" in text[parts[-1].start : parts[-1].end]
    assert parts[-1].kind == "shared_context"


def test_ambiguous_columns_and_oversize_paragraph_are_explicit_and_not_cut():
    table = "| | |\n|---|---|\n| 18 | [значение не указано] |\n"
    parts = split_structure(table, "appendix", max_chars=25)
    assert reconstructed(table, parts) == table
    row = next(p for p in parts if p.kind == "table_row")
    assert not row.headers_known
    text = "Нераспознанная таблица " * 100 + "ИСКЛЮЧЕНИЕ В КОНЦЕ"
    parts = split_structure(text, "appendix", max_chars=100)
    assert len(parts) == 1 and parts[0].oversized
    assert reconstructed(text, parts) == text


def test_new_file_is_source_bound_and_produces_automatic_readiness(tmp_path):
    source = tmp_path / "new.md"
    source.write_text(
        "# Порядок работы\n\n1. Первое правило.\n2. Второе правило, кроме особого случая."
    )
    result = build_document_structure(source)
    assert result.source == "new.md" and result.title == "Порядок работы"
    assert result.source_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result.status == "ready"
    assert [n.number for n in result.norms if n.kind == "item"] == ["1", "2"]
    output = tmp_path / "candidate"
    output.mkdir()
    summary = write_structure_bundle([result], output)
    saved = json.loads((output / "evidence-structure.json").read_text())
    assert saved["documents"][0]["source"] == "new.md"
    assert summary["documents"] == 1
    assert (
        summary["sha256"]
        == hashlib.sha256((output / "evidence-structure.json").read_bytes()).hexdigest()
    )


def test_unknown_new_file_is_degraded_with_original_text_not_silently_ready(tmp_path):
    source = tmp_path / "unknown.txt"
    source.write_text("Нераспознанный текст с важной оговоркой.")
    result = build_document_structure(source)
    assert result.status == "needs_review"
    assert "missing_document_title" in result.issues
    assert "unrecognized_legal_structure" in result.issues
    assert any("важной оговоркой" in norm.text for norm in result.norms)


def test_invalid_limits_and_duplicate_source_names_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        split_structure("text", "article", max_chars=0)
    source = tmp_path / "a.md"
    source.write_text("# Порядок\n1. Правило.")
    doc = build_document_structure(source)
    with pytest.raises(ValueError, match="Duplicate"):
        write_structure_bundle([doc, doc], tmp_path)


def test_long_article_part_splits_on_paragraphs_but_retains_its_list_intro():
    intro = "1. Не подлежат обложению страховыми взносами:\n"
    text = (
        "Статья 20.2. Исключения\n"
        + intro
        + "".join(f"{i}) Выплата при условии номер {i}.\n" for i in range(1, 60))
    )
    parts = split_structure(text, "article", max_chars=300)
    assert reconstructed(text, parts) == text
    body = [p for p in parts if p.kind == "article_part"]
    assert len(body) > 1 and all(p.keep_together for p in body)
    assert all(not p.oversized for p in body)
    assert all(intro.strip() in (p.context + text[p.start : p.end]) for p in body)


def test_optional_structure_extraction_failure_keeps_indexed_original_fallback(
    tmp_path,
):
    source = tmp_path / "ocr-only.pdf"
    source.write_bytes(b"not readable by the optional PDF extractor")
    document = build_document_structure(source)
    assert document.status == "needs_review"
    assert document.issues == ("structure_extraction_failed",)
    assert not document.norms
    assert document.source_sha256 == hashlib.sha256(source.read_bytes()).hexdigest()


def test_structure_for_selector_must_match_snapshot_source_and_canonical_norms(
    tmp_path,
):
    from src.indexing.evidence_structure import load_bound_structure
    from src.indexing.parent_context import ParentSidecar, StoredNorm

    path = tmp_path / "a.md"
    path.write_text("# Правила\n1. Условие и исключение.")
    document = build_document_structure(path)
    sidecar = ParentSidecar(
        version=3,
        snapshot_sha256="snapshot",
        entries={},
        source_sha256={document.source: document.source_sha256},
        norms={
            document.source: {
                n.parent_id: StoredNorm(kind=n.kind, number=n.number, text=n.text)
                for n in document.norms
            }
        },
    )
    write_structure_bundle([document], tmp_path, snapshot_sha256="snapshot")
    bundle_path = tmp_path / "evidence-structure.json"
    original = bundle_path.read_text()
    assert set(load_bound_structure(bundle_path, sidecar)) == {
        n.parent_id for n in document.norms
    }
    for field, replacement in (
        ("snapshot_sha256", "other"),
        ("source_sha256", "other"),
    ):
        value = json.loads(original)
        if field == "snapshot_sha256":
            value[field] = replacement
        else:
            value["documents"][0][field] = replacement
        bundle_path.write_text(json.dumps(value))
        with pytest.raises(ValueError, match="snapshot|source hash"):
            load_bound_structure(bundle_path, sidecar)
    value = json.loads(original)
    norm = value["documents"][0]["norms"][0]
    norm["text"] = norm["text"].replace("Правила", "Условия")
    norm["sha256"] = hashlib.sha256(norm["text"].encode()).hexdigest()
    bundle_path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Structural text"):
        load_bound_structure(bundle_path, sidecar)
