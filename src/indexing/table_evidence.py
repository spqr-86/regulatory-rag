"""Lossless review of cached Docling table cells before any selection is allowed."""

from __future__ import annotations

# ANCHOR: cached Docling table → typed original cells + row views + findings.
# Cell indices/spans are preserved, including empty, duplicate and invalid cells.
# No page merging, invented headers, clipping or permission to discard originals.
import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ParserCell(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    start_row_offset_idx: int
    end_row_offset_idx: int
    start_col_offset_idx: int
    end_col_offset_idx: int
    text: str
    column_header: bool = False
    row_header: bool = False
    row_section: bool = False


class ParserTableData(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    num_rows: int = Field(ge=0)
    num_cols: int = Field(ge=0)
    table_cells: list[ParserCell]


class ParserTable(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    self_ref: str
    data: ParserTableData
    prov: list[dict] = Field(default_factory=list)


class EvidenceCell(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    index: int
    start_row: int
    end_row: int
    start_col: int
    end_col: int
    text: str
    column_header: bool
    row_header: bool
    row_section: bool


class EvidenceRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    index: int
    cell_indices: tuple[int, ...]
    text: str


class TableEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    self_ref: str
    pages: tuple[int, ...]
    num_rows: int
    num_cols: int
    cells: tuple[EvidenceCell, ...]
    rows: tuple[EvidenceRow, ...]
    headers: tuple[str, ...]
    header_origin: str
    issues: tuple[str, ...]

    @property
    def cell_count(self):
        return len(self.cells)


class TableDocumentReview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal["table-evidence-review-v1"] = "table-evidence-review-v1"
    source: str
    source_sha256: str
    parser_schema: str
    parser_versions: dict[str, str]
    ir_path: str
    ir_sha256: str
    tables: tuple[TableEvidence, ...]
    cell_count: int
    cell_text_preserved: bool
    # Structural review is not an authorization to replace indexed evidence.
    original_protection_retained: bool = True


def review_cached_tables(source: Path, cache_dir: Path, *, parser_schema: str):
    """Read only the source-keyed cache used by the current installed parser.

    Missing/stale caches fail explicitly. No converter, network or model is run.
    The same key fields as DocumentProcessor._convert_and_extract bind the IR;
    the output also records its exact bytes rather than trusting a basename.
    """
    payload = source.read_bytes()
    source_hash = hashlib.sha256(payload).hexdigest()
    versions = {name: version(name) for name in ("docling", "docling-core")}
    identity = {
        "input": source_hash,
        "format": source.suffix.lower(),
        "parser_schema": parser_schema,
        "docling": versions["docling"],
        "docling_core": versions["docling-core"],
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = cache_dir / "ir" / f"{key}.json"
    raw = path.read_bytes()  # Explicit failure, never an unbound/nearest cache.
    document = json.loads(raw)
    if document.get("schema_name") != "DoclingDocument":
        raise ValueError("Expected source-keyed DoclingDocument IR")
    tables = tuple(prepare_table(t) for t in document["tables"])
    originals = [
        c["text"] for t in document["tables"] for c in t["data"]["table_cells"]
    ]
    preserved = [c.text for t in tables for c in t.cells]
    if originals != preserved:
        raise ValueError("Table review changed cell text or order")
    if source.read_bytes() != payload or path.read_bytes() != raw:
        raise ValueError("Source or parser IR changed during table review")
    return TableDocumentReview(
        source=source.name,
        source_sha256=source_hash,
        parser_schema=parser_schema,
        parser_versions=versions,
        ir_path=str(path.resolve()),
        ir_sha256=hashlib.sha256(raw).hexdigest(),
        tables=tables,
        cell_count=len(originals),
        cell_text_preserved=True,
    )


def _legend_headers(grid, ncols):
    """An explicit 1..N column legend can identify preceding literal labels.

    A textual first row alone is insufficient. This records structural evidence;
    it does not claim that subsequent tables share this schema.
    """
    for index, row in enumerate(grid[:4]):
        if [c[0].text if len(c) == 1 else "" for c in row] != [
            str(i + 1) for i in range(ncols)
        ]:
            continue
        for earlier in grid[:index]:
            labels = [c[0].text.strip() if len(c) == 1 else "" for c in earlier]
            if all(
                0 < len(t) <= 200 and re.search(r"[А-Яа-яЁёA-Za-z]", t) for t in labels
            ):
                return labels
    return None


def prepare_table(raw: dict, *, max_chars=12000) -> TableEvidence:
    if max_chars <= 0:
        raise ValueError("A positive row budget is required")
    table = ParserTable.model_validate(raw)
    nrows, ncols = table.data.num_rows, table.data.num_cols
    cells = tuple(
        EvidenceCell(
            index=i,
            start_row=c.start_row_offset_idx,
            end_row=c.end_row_offset_idx,
            start_col=c.start_col_offset_idx,
            end_col=c.end_col_offset_idx,
            text=c.text,
            column_header=c.column_header,
            row_header=c.row_header,
            row_section=c.row_section,
        )
        for i, c in enumerate(table.data.table_cells)
    )
    issues = []
    # Malformed geometry stays in cells, without allocating an unbounded grid.
    if nrows * ncols > 1_000_000:
        return TableEvidence(
            self_ref=table.self_ref,
            pages=(),
            num_rows=nrows,
            num_cols=ncols,
            cells=cells,
            rows=(),
            headers=(),
            header_origin="unknown",
            issues=("grid_too_large",),
        )
    grid = [[[] for _ in range(ncols)] for _ in range(nrows)]
    for c in cells:
        if not (
            0 <= c.start_row < c.end_row <= nrows
            and 0 <= c.start_col < c.end_col <= ncols
        ):
            issues.append("invalid_cell_geometry")
            continue
        for row in range(c.start_row, c.end_row):
            for col in range(c.start_col, c.end_col):
                grid[row][col].append(c)
    if any(len(group) > 1 for row in grid for group in row):
        issues.append("overlapping_cells")
    if any(not group for row in grid for group in row):
        issues.append("missing_grid_cells")
    headers = []
    for col in range(ncols):
        candidates = [
            c
            for c in cells
            if c.column_header and c.text.strip() and c.start_col <= col < c.end_col
        ]
        # A full-width caption alone does not name a column.
        specific = any(c.end_col - c.start_col == 1 for c in candidates)
        headers.append(
            " > ".join(dict.fromkeys(c.text.strip() for c in candidates))
            if specific
            else ""
        )
    origin = "docling_column_header"
    if not all(headers):
        legend = _legend_headers(grid, ncols)
        if legend:
            headers, origin = legend, "column_number_legend"
    if not ncols or not all(headers):
        issues.append("unknown_headers")
        origin = "unknown_or_partial"
    rows = []
    for i, row in enumerate(grid):
        indices = tuple(dict.fromkeys(c.index for group in row for c in group))
        lines = []
        for j, group in enumerate(row):
            if not group:
                lines.append(f"Колонка {j+1}: [ячейка отсутствует в IR]")
            for c in group:
                if j != c.start_col:
                    continue
                label = headers[j] or f"Колонка {j+1} [заголовок не установлен]"
                span = (
                    f" [колонки {c.start_col+1}–{c.end_col}]"
                    if c.end_col - c.start_col > 1
                    else ""
                )
                lines.append(f"{label}{span}: {c.text or '[значение не указано]'}")
        text = "\n".join(lines)
        if len(text) > max_chars:
            issues.append("oversized_row")
        rows.append(EvidenceRow(index=i, cell_indices=indices, text=text))
    return TableEvidence(
        self_ref=table.self_ref,
        pages=tuple(dict.fromkeys(p["page_no"] for p in table.prov if "page_no" in p)),
        num_rows=nrows,
        num_cols=ncols,
        cells=cells,
        rows=tuple(rows),
        headers=tuple(headers),
        header_origin=origin,
        issues=tuple(dict.fromkeys(issues)),
    )
