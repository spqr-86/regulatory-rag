"""Unit tests for production K2-v2 structural chunker and sidecar fast-path."""

from __future__ import annotations

import hashlib
import io
import sqlite3
from pathlib import Path

from scripts.build_parent_sidecar import build_sidecar
from src.indexing.file_handler import (
    DocumentProcessor,
    pipeline_fingerprint,
    resolve_chunker_mode,
)
from src.indexing.parents.chunkers import paragraphs_from_text
from src.indexing.structural_chunker import (
    K2Config,
    build_k2_children,
    build_structural_documents,
    clean_article_title,
)


def test_clean_article_title_strips_amendments_and_body():
    raw = (
        "Порядок извещения о несчастных случаях "
        "(в ред. Федерального закона от 02.07.2021 N 311-ФЗ) При групповом..."
    )
    assert clean_article_title(raw) == "Порядок извещения о несчастных случаях"


def test_k2_never_crosses_norm_boundary_g087():
    paragraphs = [
        "28. Правила охраны труда должны содержать требования по безопасности.",
        (
            "29. Инструкция по охране труда для работника разрабатывается "
            "исходя из его должности или профессии, направления трудовой "
            "деятельности или вида выполняемой работы работодателем или "
            "уполномоченным им лицом."
        ),
    ]
    children = build_k2_children("772н.md", "772н.md", paragraphs)
    assert len(children) == 2
    assert children[0].parent_id != children[1].parent_id
    assert "29." not in children[0].body
    assert "или уполномоченным им лицом" in children[1].body


def test_k2_article_title_prefix_only_on_continuations():
    long_p1 = " ".join(["Первая часть статьи о требованиях охраны труда."] * 8)
    long_p2 = " ".join(["Вторая часть статьи о порядке проведения проверки."] * 8)
    paragraphs = [
        f"Статья 229. Порядок расследования {long_p1}",
        long_p2,
    ]
    children = build_k2_children("тк рф.pdf", "тк рф.pdf", paragraphs)
    assert len(children) >= 2
    assert children[0].prefix == ""
    assert children[0].text.startswith("Статья 229.")
    assert children[1].prefix.startswith("Статья 229.")
    assert children[1].text.startswith("Статья 229.")


def test_k2_repeats_compact_list_intro():
    intro = (
        "16. На объектах защиты запрещается производить следующие действия "
        "в помещениях любого функционального назначения:"
    )
    subs = [
        f"{letter}) " + " ".join(["подробное описание запрета на объекте защиты."] * 6)
        for letter in ("а", "б", "в")
    ]
    children = build_k2_children(
        "1479 ппр.pdf",
        "1479 ппр.pdf",
        [intro, *subs],
        config=K2Config(target_chars=300, soft_max_chars=420, intro_max_chars=90),
    )
    assert len(children) >= 2
    assert any(c.intro_shortened for c in children)
    for child in children[1:]:
        assert "16. На объектах защиты" in child.body


def test_k2_maps_filtered_units_to_full_parent_ids():
    full = [
        "1. Первый пункт документа.",
        "2. Табличный пункт из приложения.",
        "3. Третий пункт документа.",
    ]
    filtered = [
        "1. Первый пункт документа.",
        "3. Третий пункт документа.",
    ]
    children = build_k2_children("doc.pdf", "doc.pdf", filtered, full_paragraphs=full)
    assert [c.parent_id for c in children] == [
        "doc.pdf::item:1:0",
        "doc.pdf::item:3:2",
    ]


def test_build_structural_documents_sets_indexing_metadata():
    paragraphs = paragraphs_from_text(
        "Статья 10. Общие положения\n\n1. Текст нормы.", wrapped=False
    )
    docs = build_structural_documents("law.md", paragraphs)
    assert docs
    meta = docs[0].metadata
    assert meta["source"] == "law.md"
    assert meta["type"] == "structural_k2_v2"
    assert meta["element_type"] == "text"
    assert meta["parent_id"] == "law.md::article:10:0"
    assert meta["norm_kind"] == "article"
    assert meta["article"] == "10"


def test_pipeline_fingerprint_differs_by_chunker_mode(monkeypatch):
    hybrid_fp = pipeline_fingerprint("hybrid")
    k2_fp = pipeline_fingerprint("structural_k2_v2")
    assert hybrid_fp["chunker"] != k2_fp["chunker"]
    assert k2_fp["chunker"]["mode"] == "structural_k2_v2"

    monkeypatch.setenv("CHUNKER_MODE", "structural_k2_v2")
    assert resolve_chunker_mode() == "structural_k2_v2"


def test_document_processor_md_uses_k2_v2_when_enabled(tmp_path):
    proc = DocumentProcessor(chunker_mode="structural_k2_v2")
    proc.cache_dir = tmp_path
    content = "28. Пункт двадцать восемь.\n\n29. Пункт двадцать девять."
    raw = content.encode("utf-8")
    docs = proc._convert_and_extract(
        io.BytesIO(raw), "sample.md", hashlib.sha256(raw).hexdigest()
    )
    assert len(docs) == 2
    assert docs[0].metadata["parent_id"] == "sample.md::item:28:0"
    assert docs[1].metadata["parent_id"] == "sample.md::item:29:1"


def _write_minimal_chroma_sqlite(
    snapshot: Path, rows: list[tuple[int, dict[str, str | int]]]
) -> None:
    snapshot.mkdir(parents=True, exist_ok=True)
    db_path = snapshot / "chroma.sqlite3"
    with sqlite3.connect(db_path) as con:
        con.execute(
            "create table embedding_metadata "
            "(id integer, key text, string_value text, int_value integer)"
        )
        for row_id, meta in rows:
            for k, v in meta.items():
                if isinstance(v, int):
                    con.execute(
                        "insert into embedding_metadata values (?, ?, null, ?)",
                        (row_id, k, v),
                    )
                else:
                    con.execute(
                        "insert into embedding_metadata values (?, ?, ?, null)",
                        (row_id, k, v),
                    )
        con.commit()


def test_build_sidecar_fast_path_and_legacy_fallback(tmp_path):
    source_docs = tmp_path / "source_docs"
    source_docs.mkdir()
    (source_docs / "doc.md").write_text(
        "1. Первый пункт правил.\n\n2. Второй пункт правил.", encoding="utf-8"
    )

    # 1. Fast-path via parent_id + skip table chunk
    snap_k2 = tmp_path / "snap_k2"
    _write_minimal_chroma_sqlite(
        snap_k2,
        [
            (
                1,
                {
                    "source": "doc.md",
                    "chunk_id": 0,
                    "chroma:document": "1. Первый пункт правил.",
                    "parent_id": "doc.md::item:1:0",
                    "element_type": "text",
                },
            ),
            (
                2,
                {
                    "source": "doc.md",
                    "chunk_id": 1,
                    "chroma:document": "Табличная строка",
                    "element_type": "table",
                },
            ),
        ],
    )
    sidecar_k2 = build_sidecar(snap_k2, source_docs)
    assert set(sidecar_k2.entries["doc.md"].keys()) == {"0"}
    assert sidecar_k2.entries["doc.md"]["0"].parent_id == "doc.md::item:1:0"

    # 2. Legacy fallback without parent_id
    snap_legacy = tmp_path / "snap_legacy"
    _write_minimal_chroma_sqlite(
        snap_legacy,
        [
            (
                1,
                {
                    "source": "doc.md",
                    "chunk_id": 0,
                    "chroma:document": "2. Второй пункт правил.",
                    "element_type": "text",
                },
            )
        ],
    )
    sidecar_legacy = build_sidecar(snap_legacy, source_docs)
    assert sidecar_legacy.entries["doc.md"]["0"].parent_id == "doc.md::item:2:1"


def test_document_processor_new_without_init_resolves_chunker_mode() -> None:
    processor = DocumentProcessor.__new__(DocumentProcessor)
    assert processor.chunker_mode == "hybrid"


def test_md_table_chunks_carry_column_header_and_section_236_style() -> None:
    """G093: Docling-style MD tables (empty header row, <!-- image --> page breaks)
    propagate column headers and table section headings to every data chunk."""
    from src.indexing.structural_chunker import build_k2_children

    filler_rows = [
        f"| {i}. | Типовые документы категории {i} по основной деятельности организации | 5 лет | |"
        for i in range(1, 8)
    ]
    paragraphs = [
        "1.3. Для удобства пользования Перечнем составлен указатель.",
        "| | | | |",
        "|---|---|---|---|",
        "| Номер статьи | Вид документа | Срок хранения документа | Примечания |",
        "| 1 | 2 | 3 | 4 |",
        "<!-- image -->",
        "| | | | |",
        "|---|---|---|---|",
        "| **1. Организация системы управления 1.1. Нормативно-правовое обеспечение деятельности** | | | |",
        *filler_rows,
        "| 8. | Правила, инструкции, регламенты (межведомственные, корпоративные): | | (1) После замены новыми |",
        "| | а) по месту утверждения; | Постоянно | |",
        "| | б) в других организациях | 1 год (1) | |",
    ]
    children = build_k2_children("236.md", "Приказ № 236", paragraphs)
    art8_chunks = [c for c in children if "Правила, инструкции" in c.text]
    assert len(art8_chunks) == 1
    chunk_text = art8_chunks[0].text
    assert "Срок хранения документа" in chunk_text
    assert "Вид документа" in chunk_text
    assert "Нормативно-правовое обеспечение деятельности" in chunk_text


def test_md_table_classic_header_propagates_and_respects_length_cap() -> None:
    """Classic Markdown tables propagate a compact header (<= 160 chars) across chunks
    and reset when plain prose resumes."""
    from src.indexing.structural_chunker import (
        DEFAULT_TABLE_HEADER_MAX_CHARS,
        build_k2_children,
    )

    long_header = (
        "| "
        + " | ".join(
            [
                "Номер по порядку",
                "Очень длинное наименование опасности производственной среды для работников",
                "Дополнительное описание защитных свойств и норм выдачи средств индивидуальной защиты на год",
            ]
        )
        + " |"
    )
    rows = [
        f"| 1.{i} | Опасность {i} при выполнении работ на производственной площадке организации | Обувь специальная, 1 пара |"
        for i in range(1, 10)
    ]
    paragraphs = [
        "Приложение № 1",
        long_header,
        "| --- | --- | --- |",
        "| 1 | 2 | 3 |",
        "| 1. Механические опасности | | |",
        *rows,
        "Общие положения после завершения таблицы действуют для всех организаций.",
    ]
    children = build_k2_children("767н.md", "Приказ № 767н", paragraphs)
    late_row_chunks = [c for c in children if "Опасность 9" in c.text]
    assert len(late_row_chunks) == 1
    first_line = late_row_chunks[0].text.splitlines()[0]
    assert first_line.startswith("[Таблица: ")
    assert len(first_line) <= DEFAULT_TABLE_HEADER_MAX_CHARS + 20
    assert "Механические опасности" in late_row_chunks[0].text

    prose_chunks = [c for c in children if "Общие положения после завершения" in c.text]
    assert len(prose_chunks) == 1
    assert "[Таблица:" not in prose_chunks[0].text
