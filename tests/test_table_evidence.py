"""Table review preserves cells and exposes unknown columns and broken spans."""

# ANCHOR: source-shaped table records → lossless cell/row evidence, never guessed
# column semantics or silently merged page continuations.
import copy
import hashlib
import json

import pytest

from src.indexing.table_evidence import prepare_table


def cell(row, col, text, *, end_row=None, end_col=None, header=False):
    return {
        "start_row_offset_idx": row,
        "end_row_offset_idx": end_row or row + 1,
        "start_col_offset_idx": col,
        "end_col_offset_idx": end_col or col + 1,
        "text": text,
        "column_header": header,
    }


def table(cells, rows=3, cols=2):
    return {
        "self_ref": "#/tables/0",
        "prov": [{"page_no": 1}],
        "data": {"num_rows": rows, "num_cols": cols, "table_cells": cells},
    }


def test_multilevel_headers_spans_and_empty_values_remain_explicit():
    raw = table(
        [
            cell(0, 0, "Фактор", header=True),
            cell(0, 1, "Периодичность", header=True),
            cell(1, 0, "18. Управление", end_row=3),
            cell(1, 1, "1 раз в 2 года"),
            cell(2, 1, ""),
        ]
    )
    before = copy.deepcopy(raw)
    result = prepare_table(raw)
    assert result.cell_count == 5 and len(result.rows) == 3
    assert result.headers == ("Фактор", "Периодичность")
    assert result.cells[2].end_row == 3
    assert "[значение не указано]" in result.rows[-1].text
    assert "18. Управление" in result.rows[-1].text
    assert not result.issues
    assert raw == before


def test_numeric_column_legend_can_bind_unflagged_text_headers():
    raw = table(
        [
            cell(0, 0, "Вид документа"),
            cell(0, 1, "Срок хранения"),
            cell(1, 0, "1"),
            cell(1, 1, "2"),
            cell(2, 0, "Приказ"),
            cell(2, 1, "5 лет"),
        ]
    )
    result = prepare_table(raw)
    assert result.headers == ("Вид документа", "Срок хранения")
    assert result.header_origin == "column_number_legend"
    assert result.cell_count == len(raw["data"]["table_cells"])


def test_unknown_headers_and_bad_geometry_do_not_erase_cell_text():
    raw = table(
        [cell(0, 0, ""), cell(0, 1, ""), cell(1, 0, "УТВЕРЖДАЮ"), cell(1, 1, "")],
        rows=2,
    )
    result = prepare_table(raw)
    assert "unknown_headers" in result.issues
    assert "УТВЕРЖДАЮ" in result.rows[-1].text
    raw["data"]["table_cells"].append(cell(1, 2, "ВАЖНО ЗА ПРЕДЕЛАМИ СЕТКИ"))
    result = prepare_table(raw)
    assert "invalid_cell_geometry" in result.issues
    assert result.cells[-1].text == "ВАЖНО ЗА ПРЕДЕЛАМИ СЕТКИ"


def test_overlaps_and_long_rows_are_findings_not_clipped_or_deduplicated():
    raw = table(
        [
            cell(0, 0, "Одна ячейка"),
            cell(0, 0, "Другая ячейка"),
            cell(1, 1, "Условие " * 2000 + "ИСКЛЮЧЕНИЕ"),
        ],
        rows=2,
    )
    result = prepare_table(raw, max_chars=200)
    assert "overlapping_cells" in result.issues
    assert "oversized_row" in result.issues
    assert result.cells[-1].text.endswith("ИСКЛЮЧЕНИЕ")
    assert "ИСКЛЮЧЕНИЕ" in result.rows[-1].text


def test_cache_review_requires_exact_source_parser_identity_and_preserves_cells(
    tmp_path, monkeypatch
):
    from src.indexing import table_evidence as module

    monkeypatch.setattr(module, "version", lambda _: "test")
    source = tmp_path / "source.md"
    source.write_text("# Правила\n| Поле | Значение |")
    identity = {
        "input": hashlib.sha256(source.read_bytes()).hexdigest(),
        "format": ".md",
        "parser_schema": "parser",
        "docling": "test",
        "docling_core": "test",
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = tmp_path / "cache" / "ir"
    cache.mkdir(parents=True)
    raw = {
        "schema_name": "DoclingDocument",
        "tables": [
            table(
                [
                    cell(0, 0, "Повтор"),
                    cell(0, 1, "Повтор"),
                    cell(1, 0, ""),
                    cell(1, 1, "Конец"),
                ],
                rows=2,
            )
        ],
    }
    path = cache / (key + ".json")
    path.write_text(json.dumps(raw))
    result = module.review_cached_tables(source, cache.parent, parser_schema="parser")
    assert result.cell_count == 4 and result.cell_text_preserved
    assert result.original_protection_retained
    assert result.ir_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [c.text for c in result.tables[0].cells] == ["Повтор", "Повтор", "", "Конец"]
    source.write_text(source.read_text() + " Изменение редакции.")
    with pytest.raises(FileNotFoundError):
        module.review_cached_tables(source, cache.parent, parser_schema="parser")
