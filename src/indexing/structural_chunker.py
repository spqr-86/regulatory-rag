"""Production K2-v2 small structure-first chunker with born-with parent_id."""

# ANCHOR: source paragraphs + parse_units -> small structural Child chunks with exact parent_id.
# Input: source text (or PDF bytes + optional Docling tables bbox mask).
# Output: list[K2Child] or list[Document] with parent_id, norm_kind, article, parent_section.
# Invariants: never crosses Norm boundary, packs up to target_chars=450, soft_max_chars=675,
# repeats compact list intro (<=150), uses article_title prefix only on article continuations.

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from langchain_core.documents import Document

from src.indexing.parents.chunkers import (
    SUBITEM_RE,
    Unit,
    paragraphs_from_text,
    parse_units,
    split_sentences,
)
from src.indexing.parents.norms import Norm

DEFAULT_TARGET_CHARS = 450
DEFAULT_SOFT_MAX_CHARS = 675
DEFAULT_INTRO_MAX_CHARS = 150
DEFAULT_TABLE_HEADER_MAX_CHARS = 160
DEFAULT_TABLE_SECTION_MAX_CHARS = 140
DEFAULT_TITLE_MAX_CHARS = 44
DEFAULT_ARTICLE_TITLE_MAX_CHARS = 110

_MD_TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$")
_MD_TABLE_ITEM_NUM_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[а-яёa-z]\))$", re.IGNORECASE)
_MD_HTML_COMMENT_RE = re.compile(r"^\s*<!--.*-->\s*$")


def _is_md_table_row(line: str) -> bool:
    s = line.strip()
    return len(s) >= 3 and s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def _md_table_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _is_empty_table_row(cells: list[str]) -> bool:
    return all(not c for c in cells)


def _is_column_numbers_row(cells: list[str]) -> bool:
    non_empty = [c for c in cells if c]
    if len(non_empty) < 2 or not all(c.isdigit() for c in non_empty):
        return False
    return [int(c) for c in non_empty] == list(range(1, len(non_empty) + 1))


def _extract_table_section(cells: list[str]) -> str | None:
    """Detect a single-cell section heading row inside a Markdown table."""
    if len(cells) < 2:
        return None
    non_empty = [c for c in cells if c]
    if len(non_empty) != 1:
        return None
    raw = non_empty[0].strip()
    is_bold = raw.startswith("**") and raw.endswith("**")
    clean = raw.strip("*").strip()
    if len(clean) < 4 or len(clean) > 180:
        return None
    if is_bold or re.match(
        r"^(?:\d+(?:\.\d+)*\.?\s+|[IVXLCDM]+\.\s+|Раздел\s+)", clean
    ):
        return clean
    return None


def _extract_table_header(cells: list[str], *, after_sep: bool = False) -> str | None:
    """Extract compact column-header string if cells look like a table header."""
    non_empty = [c.strip("*").strip() for c in cells if c.strip()]
    if len(non_empty) < 2:
        return None
    if _is_column_numbers_row(cells):
        return None
    if after_sep:
        first = cells[0].strip("*").strip()
        if not first or _MD_TABLE_ITEM_NUM_RE.match(first):
            return None
        if sum(len(c) for c in non_empty) > 350:
            return None
    return compact(" | ".join(non_empty), DEFAULT_TABLE_HEADER_MAX_CHARS)


PrefixMode = Literal["doc_address", "none", "article_title"]

_PROPER_TITLE_WORDS = frozenset(
    {
        "Российской",
        "Федерации",
        "Федерального",
        "Кодекса",
        "Правительства",
        "Министерства",
        "Государственной",
        "Трудового",
        "РФ",
        "СССР",
        "МЧС",
        "Минтруда",
    }
)


@dataclass(frozen=True)
class K2Config:
    target_chars: int = DEFAULT_TARGET_CHARS
    soft_max_chars: int = DEFAULT_SOFT_MAX_CHARS
    intro_max_chars: int = DEFAULT_INTRO_MAX_CHARS
    prefix_mode: PrefixMode = "article_title"


@dataclass(frozen=True)
class K2Child:
    id: str
    doc: str
    parent_id: str
    norm_kind: str
    norm_number: str
    heading: str
    unit_title: str
    text: str
    body: str
    prefix: str
    word_fallback: bool
    intro_shortened: bool


def compact(text: str, limit: int) -> str:
    """Truncate text at word boundary to at most `limit` chars with ellipsis."""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0] + "…"


def bounded_pieces(text: str, limit: int) -> list[str]:
    """Split text by sentences, then words, hard-splitting only oversized tokens."""
    out: list[str] = []
    for sentence in split_sentences(text, limit):
        if len(sentence) <= limit:
            out.append(sentence)
            continue
        buf = ""
        for token in sentence.split():
            if buf and len(buf) + 1 + len(token) > limit:
                out.append(buf)
                buf = ""
            while len(token) > limit:
                if buf:
                    out.append(buf)
                    buf = ""
                out.append(token[:limit])
                token = token[limit:]
            buf = (buf + " " + token).strip()
        if buf:
            out.append(buf)
    return out


def clean_article_title(raw: str) -> str:
    """Extract clean article heading without '(в ред. ...)' or PDF-merged body text."""
    s = re.split(r"\s*\((?:в ред\.|введена|утратил[ао]? силу)", raw, maxsplit=1)[
        0
    ].strip()
    for m in re.finditer(r"(?<=.{12})\s+([А-ЯЁ](?:[а-яё]{2,}|\s+[а-яё]{2,}))", s):
        first_word = m.group(1).split()[0]
        if first_word not in _PROPER_TITLE_WORDS:
            s = s[: m.start()].strip()
            break
    s = s.rstrip(".;:")
    return compact(s, DEFAULT_ARTICLE_TITLE_MAX_CHARS)


def _norm_prefix(
    title: str,
    kind: str,
    number: str,
    unit_title: str,
    prefix_mode: PrefixMode,
) -> str:
    if prefix_mode == "none":
        return ""
    if prefix_mode == "article_title":
        if kind == "article":
            cleaned = clean_article_title(unit_title)
            return f"Статья {number}. {cleaned}" if cleaned else f"Статья {number}"
        return ""
    address = (
        f"ст. {number}"
        if kind == "article"
        else f"п. {number}" if kind == "item" else "вводная"
    )
    short_title = compact(title, DEFAULT_TITLE_MAX_CHARS)
    return f"{short_title} › {address}" if short_title else address


def _split_long_paragraph(
    text: str, target_chars: int, soft_max_chars: int
) -> list[tuple[str, bool]]:
    """Split a paragraph > soft_max_chars by sentences first; word fallback only if 1 sentence > soft_max."""
    packed = split_sentences(text, target_chars)
    out: list[tuple[str, bool]] = []
    for piece in packed:
        if len(piece) <= soft_max_chars:
            out.append((piece, False))
        else:
            for sub in bounded_pieces(piece, target_chars):
                out.append((sub, True))
    return out


def _map_parent_ids(
    filtered_units: Sequence[Unit],
    full_units: Sequence[Unit] | None,
    doc: str,
) -> list[str]:
    """Map each unit in `filtered_units` monotonically to its canonical Norm.id in `full_units`."""
    if full_units is None:
        return [
            Norm(doc, u.kind, u.number, tuple(u.paragraphs), idx).id
            for idx, u in enumerate(filtered_units)
        ]
    full_norms = [
        Norm(doc, u.kind, u.number, tuple(u.paragraphs), idx)
        for idx, u in enumerate(full_units)
    ]
    ids: list[str] = []
    cursor = 0
    for u in filtered_units:
        key = (u.kind, u.number)
        matched_id: str | None = None
        for k in range(cursor, len(full_units)):
            if (full_units[k].kind, full_units[k].number) == key:
                matched_id = full_norms[k].id
                cursor = k + 1
                break
        if matched_id is None:
            # Fallback if a filtered unit has no counterpart in full_units.
            matched_id = Norm(doc, u.kind, u.number, tuple(u.paragraphs), len(ids)).id
        ids.append(matched_id)
    return ids


def build_k2_children(
    doc: str,
    title: str,
    paragraphs: list[str],
    *,
    config: K2Config | None = None,
    full_paragraphs: list[str] | None = None,
) -> list[K2Child]:
    """Build small structural children strictly inside each parse_units() Norm."""
    cfg = config or K2Config()
    units = parse_units(paragraphs)
    full_units = parse_units(full_paragraphs) if full_paragraphs is not None else None
    parent_ids = _map_parent_ids(units, full_units, doc)
    result: list[K2Child] = []

    for ordinal, (unit, parent_id) in enumerate(zip(units, parent_ids)):
        norm = Norm(doc, unit.kind, unit.number, tuple(unit.paragraphs), ordinal)
        prefix = _norm_prefix(
            title, unit.kind, unit.number, unit.title, cfg.prefix_mode
        )

        def emit(body: str, *, word_fallback: bool, intro_shortened: bool) -> None:
            use_prefix = prefix
            if (
                cfg.prefix_mode == "article_title"
                and use_prefix
                and body.startswith(f"Статья {unit.number}.")
            ):
                use_prefix = ""
            text = f"{use_prefix}\n{body}" if use_prefix else body
            result.append(
                K2Child(
                    id=f"{parent_id}::k2:{len(result)}",
                    doc=doc,
                    parent_id=parent_id,
                    norm_kind=unit.kind,
                    norm_number=unit.number,
                    heading=unit.heading,
                    unit_title=unit.title,
                    text=text,
                    body=body,
                    prefix=use_prefix,
                    word_fallback=word_fallback,
                    intro_shortened=intro_shortened,
                )
            )

        whole = norm.text
        if len(whole) <= cfg.soft_max_chars:
            emit(whole, word_fallback=False, intro_shortened=False)
            continue

        buf: list[str] = []
        buf_is_sublist = False
        buf_intro_shortened = False
        buf_has_table_data = False
        buf_table_header = ""
        buf_table_section = ""
        active_intro = ""
        active_table_header = ""
        active_table_section = ""
        expect_header_after_sep = False

        def _prepend_table_ctx(body: str, header: str, section: str) -> str:
            if not header:
                return body
            # Skip if this chunk already starts with/contains the raw header cells.
            if header in body:
                return body
            prefix_lines = [f"[Таблица: {header}]"]
            if section and section not in body:
                prefix_lines.append(
                    f"[Раздел таблицы: {compact(section, DEFAULT_TABLE_SECTION_MAX_CHARS)}]"
                )
            return "\n".join(prefix_lines) + "\n" + body

        def flush() -> None:
            nonlocal buf, buf_is_sublist, buf_intro_shortened
            nonlocal buf_has_table_data, buf_table_header, buf_table_section
            if buf:
                body = "\n".join(buf)
                if buf_has_table_data and buf_table_header:
                    body = _prepend_table_ctx(body, buf_table_header, buf_table_section)
                emit(
                    body,
                    word_fallback=False,
                    intro_shortened=buf_intro_shortened,
                )
                buf = []
                buf_is_sublist = False
                buf_intro_shortened = False
                buf_has_table_data = False
                buf_table_header = ""
                buf_table_section = ""

        paras = unit.paragraphs
        for idx, para in enumerate(paras):
            is_table = _is_md_table_row(para)
            if is_table:
                if _MD_TABLE_SEP_RE.match(para):
                    prev_para = paras[idx - 1] if idx > 0 else ""
                    if _is_md_table_row(prev_para):
                        prev_cells = _md_table_cells(prev_para)
                        hdr = _extract_table_header(prev_cells, after_sep=False)
                        if hdr:
                            flush()
                            active_table_header = hdr
                            active_table_section = ""
                            expect_header_after_sep = False
                        elif _is_empty_table_row(prev_cells):
                            expect_header_after_sep = not active_table_header
                    else:
                        expect_header_after_sep = not active_table_header
                else:
                    cells = _md_table_cells(para)
                    if expect_header_after_sep:
                        hdr = _extract_table_header(cells, after_sep=True)
                        expect_header_after_sep = False
                        if hdr:
                            flush()
                            active_table_header = hdr
                            active_table_section = ""
                    if not _is_empty_table_row(cells) and not _is_column_numbers_row(
                        cells
                    ):
                        sec = _extract_table_section(cells)
                        if sec:
                            flush()
                            active_table_section = sec
            elif not _MD_HTML_COMMENT_RE.match(para):
                if buf_has_table_data:
                    flush()
                active_table_header = ""
                active_table_section = ""
                expect_header_after_sep = False

            is_table_data = (
                is_table
                and not _MD_TABLE_SEP_RE.match(para)
                and not _is_empty_table_row(_md_table_cells(para))
                and not _is_column_numbers_row(_md_table_cells(para))
                and _extract_table_section(_md_table_cells(para)) is None
                and (
                    not active_table_header
                    or compact(
                        " | ".join(
                            c.strip("*").strip()
                            for c in _md_table_cells(para)
                            if c.strip()
                        ),
                        DEFAULT_TABLE_HEADER_MAX_CHARS,
                    )
                    != active_table_header
                )
            )

            is_sub = bool(SUBITEM_RE.match(para))

            if not is_sub:
                if buf_is_sublist:
                    flush()
                if is_table_data and buf and not buf_has_table_data:
                    flush()
                if len(para) <= cfg.soft_max_chars:
                    if not buf:
                        buf = [para]
                        if is_table_data:
                            buf_has_table_data = True
                            buf_table_header = active_table_header
                            buf_table_section = active_table_section
                        if len(para) > cfg.target_chars and not para.rstrip().endswith(
                            ":"
                        ):
                            flush()
                    elif len("\n".join(buf)) + 1 + len(para) <= cfg.target_chars:
                        buf.append(para)
                        if is_table_data and not buf_has_table_data:
                            buf_has_table_data = True
                            buf_table_header = active_table_header
                            buf_table_section = active_table_section
                    else:
                        flush()
                        buf = [para]
                        if is_table_data:
                            buf_has_table_data = True
                            buf_table_header = active_table_header
                            buf_table_section = active_table_section
                        if len(para) > cfg.target_chars and not para.rstrip().endswith(
                            ":"
                        ):
                            flush()
                else:
                    flush()
                    for piece, fb in _split_long_paragraph(
                        para, cfg.target_chars, cfg.soft_max_chars
                    ):
                        if is_table_data and active_table_header:
                            piece = _prepend_table_ctx(
                                piece, active_table_header, active_table_section
                            )
                        emit(piece, word_fallback=fb, intro_shortened=False)
                active_intro = para if para.rstrip().endswith(":") else ""
                continue

            rep_intro = (
                compact(active_intro, cfg.intro_max_chars) if active_intro else ""
            )
            rep_shortened = bool(rep_intro and rep_intro != active_intro)

            if buf:
                candidate_len = len("\n".join(buf)) + 1 + len(para)
                only_intro_in_buf = len(buf) == 1 and buf[0] in (
                    active_intro,
                    rep_intro,
                )
                limit_here = (
                    cfg.soft_max_chars if only_intro_in_buf else cfg.target_chars
                )
                if candidate_len <= limit_here:
                    buf.append(para)
                    buf_is_sublist = True
                    continue
                flush()

            intro_cost = len(rep_intro) + 1 if rep_intro else 0
            if intro_cost + len(para) <= cfg.soft_max_chars:
                if rep_intro:
                    buf = [rep_intro, para]
                    buf_intro_shortened = rep_shortened
                else:
                    buf = [para]
                    buf_intro_shortened = False
                buf_is_sublist = True
                if intro_cost + len(para) > cfg.target_chars:
                    flush()
            else:
                sub_target = max(150, cfg.target_chars - intro_cost)
                sub_soft = max(250, cfg.soft_max_chars - intro_cost)
                for piece, fb in _split_long_paragraph(para, sub_target, sub_soft):
                    body = f"{rep_intro}\n{piece}" if rep_intro else piece
                    emit(
                        body,
                        word_fallback=fb,
                        intro_shortened=rep_shortened if rep_intro else False,
                    )

        flush()

    return result


def _table_bboxes_by_page(
    doc: Any,
) -> dict[int, list[tuple[float, float, float, float]]]:
    """Extract Docling table bounding boxes in top-left PDF coordinates, keyed by 1-based page."""
    boxes: dict[int, list[tuple[float, float, float, float]]] = {}
    tables = getattr(doc, "tables", None) or []
    pages = getattr(doc, "pages", None) or {}
    for tbl in tables:
        for prov in getattr(tbl, "prov", None) or []:
            pno = getattr(prov, "page_no", None)
            bbox = getattr(prov, "bbox", None)
            if pno is None or bbox is None or pno not in pages:
                continue
            page_height = pages[pno].size.height
            top_left = (
                bbox.to_top_left_origin(page_height)
                if hasattr(bbox, "to_top_left_origin")
                else bbox
            )
            boxes.setdefault(pno, []).append(
                (top_left.l, top_left.t, top_left.r, top_left.b)
            )
    return boxes


def extract_pdf_paragraphs(
    pdf_bytes: bytes, docling_doc: Any | None = None
) -> tuple[list[str], list[str] | None]:
    """Extract (filtered_paragraphs, full_paragraphs) from PDF bytes via PyMuPDF.

    When `docling_doc` has tables with bounding boxes, text blocks whose center
    falls inside a table bbox are excluded from `filtered_paragraphs` so tables
    are handled exclusively by `explicit_table_chunks` without duplication.
    """
    import pymupdf

    table_boxes = _table_bboxes_by_page(docling_doc) if docling_doc is not None else {}
    full_pages: list[str] = []
    kept_blocks: list[str] = []

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page_no, page in enumerate(pdf, start=1):
            full_pages.append(page.get_text())
            boxes = table_boxes.get(page_no)
            if not boxes:
                kept_blocks.append(full_pages[-1])
                continue
            for block in page.get_text("blocks"):
                if block[6] != 0:
                    continue
                cx = (block[0] + block[2]) / 2
                cy = (block[1] + block[3]) / 2
                if not any(
                    left <= cx <= right and top <= cy <= bottom
                    for (left, top, right, bottom) in boxes
                ):
                    kept_blocks.append(block[4])

    full_paras = paragraphs_from_text("\n".join(full_pages), wrapped=True)
    if not table_boxes:
        return full_paras, None
    filtered_paras = paragraphs_from_text("\n".join(kept_blocks), wrapped=True)
    return filtered_paras, full_paras


def build_structural_documents(
    source: str,
    paragraphs: list[str],
    *,
    full_paragraphs: list[str] | None = None,
    config: K2Config | None = None,
) -> list[Document]:
    """Convert K2-v2 children into LangChain Documents with indexing metadata."""
    children = build_k2_children(
        doc=source,
        title=source,
        paragraphs=paragraphs,
        config=config,
        full_paragraphs=full_paragraphs,
    )
    docs: list[Document] = []
    for child in children:
        if child.norm_kind == "article":
            cleaned = clean_article_title(child.unit_title)
            article_head = (
                f"Статья {child.norm_number}. {cleaned}"
                if cleaned
                else f"Статья {child.norm_number}"
            )
            parent_section = article_head
            heading_path = (
                f"{child.heading} > {article_head}" if child.heading else article_head
            )
        else:
            parent_section = child.heading or "Document start"
            heading_path = child.heading

        meta: dict[str, Any] = {
            "source": source,
            "type": "structural_k2_v2",
            "element_type": "text",
            "parent_id": child.parent_id,
            "norm_kind": child.norm_kind,
            "parent_section": parent_section,
            "heading_path": heading_path,
        }
        if child.norm_kind == "article" and child.norm_number:
            meta["article"] = child.norm_number
        docs.append(Document(page_content=child.text, metadata=meta))
    return docs
