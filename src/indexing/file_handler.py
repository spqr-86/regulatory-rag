from __future__ import annotations

import hashlib
import io
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple, Union

from docling.document_converter import DocumentConverter
from langchain_core.documents import Document

from config.settings import settings
from src.indexing.parents.chunkers import paragraphs_from_text
from src.indexing.structural_chunker import (
    DEFAULT_INTRO_MAX_CHARS,
    DEFAULT_SOFT_MAX_CHARS,
    DEFAULT_TARGET_CHARS,
    build_structural_documents,
    extract_pdf_paragraphs,
)
from src.indexing.table_rows import explicit_table_chunks
from utils.logging import logger

VALID_CHUNKER_MODES = ("hybrid", "structural_k2_v2")

FileLike = Union[str, os.PathLike, io.BufferedIOBase, io.BytesIO, io.StringIO]

# Chunk-cache version changes when normalization or occurrence identity changes.
PIPELINE_VERSION = "v3.9-table-empty-cells"
PARSER_VERSION = "v1-complete-docling"
CHUNKER_MAX_TOKENS = 400
CHUNKER_MERGE_PEERS = True


# ANCHOR: parse/cache structural chunks; bind provenance per input before dedup.
# Input: files/streams. Output: documents and a per-file processing_report.
# Strict mode rejects any failed/empty input; cache keys fingerprint the pipeline.
@dataclass(frozen=True)
class ProcessingResult:
    source: str
    chunk_count: int
    error: str | None = None


class ProcessingError(ValueError):
    """One or more required inputs failed to produce chunks."""


# --- Constants for filtering and grouping ---
# bbox height threshold: below this the bbox is considered noise (visual artifacts, footer).
# Text is kept — bbox is just nulled (visual_proof won't work,
# but retrieval stays complete). Previously the item was dropped entirely — this
# caused short single-line regulatory clauses to be lost (see PPRF 2464).
MIN_BBOX_HEIGHT = 7
MAX_CHUNK_SIZE = settings.CHUNK_SIZE

# Whole-line boilerplate only: never remove arbitrary inline URLs or legal IDs.
_NOISE_PATTERNS = re.compile(
    r"^(?:Скачано с[^\n]*|Премиальная версия[^\n]*|"
    r"Страница\s+\d+(?:\s+(?:из|/)\s*\d+)?|"
    r"https?://(?:www\.)?1otruda\.ru/\S*|"
    r"\d{2}\.\d{2}\.\d{4},?\s+\d{2}:\d{2})$",
    re.IGNORECASE,
)


# «…членов комиссии.\n73\n.»: the chunker cuts between a clause number and its
# text, so the number ends the previous chunk and reads as that clause's address.
_DANGLING_NUMBER_RE = re.compile(r"(?:^|\n)[ \t]*(\d+(?:\.\d+)*)[ \t]*\n?[ \t]*\.\s*$")


def split_dangling_number(text: str) -> tuple[str, Optional[str]]:
    """Strip a trailing bare clause number «N.»; return (text, number)."""
    m = _DANGLING_NUMBER_RE.search(text)
    if not m:
        return text, None
    return text[: m.start()].rstrip(), m.group(1)


def _clean_noise(text: str) -> str:
    """Remove recognized boilerplate lines; preserve identifiers and inline URLs."""
    text = unicodedata.normalize("NFC", text).replace("–", "—")
    lines = [
        line
        for line in text.splitlines()
        if not _NOISE_PATTERNS.fullmatch(line.strip())
    ]
    return re.sub(r" {2,}", " ", "\n".join(lines)).strip()


# ANCHOR: law address. Docling sometimes labels «Статья N. …» as plain text
# (426-ФЗ ст. 13, 21), so the chunker glues the article onto the previous one.
# promote_lost_article_headings() relabels such items as section headers before
# chunking; annotate_article_parts() then writes article/part/part_inherited
# into chunk metadata (part = last «N. Заглавная» marker within the article).
_ARTICLE_HEADING_RE = re.compile(r"Статья\s+\d+(?:\.\d+)*\.\s+\S")
_ARTICLE_NUM_RE = re.compile(r"Статья\s+(\d+(?:\.\d+)*)\.")
# «2. Работник обязан…»; «9. а)» / «4. международного» are Docling list numbers.
_PART_RE = re.compile(r"^(\d+(?:\.\d+)*)\.[ \t]*\n?[ \t]*(?=[А-ЯЁ])", re.MULTILINE)
_BARE_PART_RE = re.compile(r"(?:^|\n)(\d+(?:\.\d+)*)\.\s*$")


def is_article_heading(text: str) -> bool:
    """True when a line opens a law article: «Статья N. Название»."""
    return _ARTICLE_HEADING_RE.match(" ".join(text.split())) is not None


# Docling glues law structure into paragraphs. «Статья N. Название (в ред. …)
# тело» as one item (ТК ст. 82, 173, 349, 370) outgrows the chunk budget as a
# heading: HybridChunker drops it and the body never reaches any chunk. «… конец
# статьи. Статья N. Название …» inside a paragraph (ТК ст. 5, 6, 174, 349.1)
# leaves the next article under the previous heading. Items are cut at inner
# «Статья N.» and at the amendment note right after a title; a title followed
# by a note becomes its own item, a title whose end is unknown stays glued to
# its body as a PARAGRAPH (never promoted, resolved per chunk in
# _process_docling_document).
_GLUED_BODY_RE = re.compile(r"\s\((?:в ред\.|введен|Статья в ред\.)")
_INNER_ARTICLE_RE = re.compile(r"(?<=[.)])\s+(?=Статья\s+\d+(?:\.\d+)*\.\s+[А-ЯЁ])")
# Longest real title (ТК ст. 351.7) is ~510 chars.
_MAX_TITLE_CHARS = 600
_BARE_ARTICLE_RE = re.compile(r"Статья\s+\d+(?:\.\d+)*\.")


def _article_segments(text: str) -> list[tuple[str, bool]]:
    """Split text into (segment, title_end_known) at article boundaries."""
    starts = [0] + [m.end() for m in _INNER_ARTICLE_RE.finditer(text)]
    ends = starts[1:] + [len(text)]
    cuts = set(starts)
    titled = set()
    for s, e in zip(starts, ends):
        if not is_article_heading(text[s:e]):
            continue
        note = _GLUED_BODY_RE.search(text, s, e)
        if (
            note
            and note.start() - s <= _MAX_TITLE_CHARS
            and text[note.end() : e].strip()
        ):
            cuts.add(note.start())
            titled.add(s)
    points = sorted(cuts) + [len(text)]
    return [
        (text[a:b].strip(), a in titled or not is_article_heading(text[a:b]))
        for a, b in zip(points, points[1:])
        if text[a:b].strip()
    ]


def split_glued_article_headings(doc: Any) -> int:
    """Cut items at inner article headings and amendment notes; return count."""
    from docling_core.types.doc import DocItemLabel

    glued = [
        (item, segments)
        for item in doc.texts
        if len(segments := _article_segments(item.text)) > 1
    ]
    for item, segments in glued:
        prev = item
        item.text = item.orig = segments[0][0]
        for text, title_known in segments[1:]:
            prev = doc.insert_text(
                sibling=prev,
                label=DocItemLabel.TEXT if title_known else DocItemLabel.PARAGRAPH,
                text=text,
                prov=item.prov[0] if item.prov else None,
            )
    return len(glued)


def _inline_title(line: str) -> str:
    """Short heading for «Статья N. Название тело…» whose title end is unknown."""
    line = " ".join(line.split())
    if len(line) <= 200:
        return line
    return line[:200].rsplit(" ", 1)[0] + "…"


def resolve_inline_article(
    headings: list[str], text: str, inline: dict[tuple[str, ...], str]
) -> tuple[list[str], bool]:
    """Swap the article heading for an article that opened inside the text.

    `inline` maps a chunker heading path to the last article met in its text;
    later chunks under the same path belong to that article. Returns the heading
    path and whether the chunk itself opens with the article line.
    """
    key = tuple(headings)
    lines = text.split("\n")
    if is_article_heading(lines[0]):
        current = _inline_title(lines[0])
    else:
        current = inline.get(key)
    # The chunker may cut a long paragraph right after «Статья N.».
    found = [
        line
        for line in lines
        if is_article_heading(line) or _BARE_ARTICLE_RE.fullmatch(line.strip())
    ]
    if found:
        inline[key] = _inline_title(found[-1])
    if current is None:
        return headings, False
    if headings and is_article_heading(headings[-1]):
        headings = headings[:-1]
    return [*headings, current], is_article_heading(lines[0])


def headings_by_ref(doc: Any) -> dict[str, list[str]]:
    """Heading path for every item, as HierarchicalChunker tracks it."""
    from docling_core.types.doc import SectionHeaderItem, TitleItem

    by_level: dict[int, str] = {}
    paths: dict[str, list[str]] = {}
    for item, _ in doc.iterate_items():
        if isinstance(item, (TitleItem, SectionHeaderItem)):
            level = item.level if isinstance(item, SectionHeaderItem) else 0
            by_level = {k: v for k, v in by_level.items() if k < level}
            by_level[level] = item.text
            continue
        paths[item.self_ref] = [by_level[k] for k in sorted(by_level)]
    return paths


def promote_lost_article_headings(doc: Any) -> int:
    """Relabel plain-text «Статья N.» items as section headers; return count."""
    from docling_core.types.doc import DocItemLabel, SectionHeaderItem, TextItem

    article_levels = [
        t.level
        for t in doc.texts
        if isinstance(t, SectionHeaderItem) and is_article_heading(t.text)
    ]
    level = article_levels[0] if article_levels else 1
    promoted = 0
    for i, item in enumerate(doc.texts):
        if (
            type(item) is TextItem
            and item.label == DocItemLabel.TEXT
            and is_article_heading(item.text)
        ):
            fields = item.model_dump(exclude={"label"})
            doc.texts[i] = SectionHeaderItem(**fields, level=level)
            promoted += 1
    return promoted


# Docling also labels amendment notes and wrapped lines as headings (ТК: «(в ред.
# … 311-ФЗ)», «их защиты», «28.11.2019 N 37-П.»). All ТК headings share level 1,
# so such a line replaces the article heading for every chunk after it. Real law
# headings start with a capital letter; these start lowercase, «(» or a date.
_FAKE_LAW_HEADING_RE = re.compile(
    r"^(?:[a-zа-яё(]|\d{2}\.\d{2}\.\d{4}|КонсультантПлюс)"
)


def is_fake_law_heading(text: str) -> bool:
    """True for a heading line that cannot open a law structural unit."""
    return _FAKE_LAW_HEADING_RE.match(" ".join(text.split())) is not None


def demote_fake_law_headings(doc: Any) -> int:
    """Relabel fake headings after the first article as plain text; return count."""
    from docling_core.types.doc import DocItemLabel, SectionHeaderItem, TextItem

    demoted = 0
    seen_article = False
    for i, item in enumerate(doc.texts):
        if not isinstance(item, SectionHeaderItem):
            continue
        if is_article_heading(item.text):
            seen_article = True
        elif seen_article and is_fake_law_heading(item.text):
            fields = item.model_dump(exclude={"label", "level"})
            doc.texts[i] = TextItem(**fields, label=DocItemLabel.TEXT)
            demoted += 1
    return demoted


def annotate_article_parts(chunks: List[Document]) -> None:
    """Write article / part / part_inherited for chunks under «Статья N.»."""
    article_has_parts: dict[str, bool] = {}
    bodies: list[tuple[Document, str, str]] = []
    for ch in chunks:
        # Last match: a chapter heading may carry a repealed article (ТК гл. 14).
        found = _ARTICLE_NUM_RE.findall(ch.metadata.get("heading_path", ""))
        if not found:
            continue
        article = found[-1]
        lines = ch.page_content.split("\n")
        if lines and is_article_heading(lines[0]):
            lines = lines[1:]
        body = "\n".join(lines)
        bodies.append((ch, article, body))
        article_has_parts[article] = article_has_parts.get(article, False) or bool(
            _PART_RE.search(body) or _BARE_PART_RE.search(body)
        )

    current: dict[str, str] = {}
    for ch, article, body in bodies:
        ch.metadata["article"] = article
        if not article_has_parts[article]:
            continue
        markers = _PART_RE.findall(body)
        # Chunker may cut right after «1.»; the part text opens the next chunk.
        if bare := _BARE_PART_RE.search(body):
            markers.append(bare.group(1))
        starts = _PART_RE.match(body)
        part = starts.group(1) if starts else current.get(article)
        if part is not None:
            ch.metadata["part"] = part
            ch.metadata["part_inherited"] = starts is None
            ch.metadata["part_end"] = markers[-1] if markers else part
        if markers:
            current[article] = markers[-1]


def resolve_chunker_mode(chunker_mode: str | None = None) -> str:
    """Resolve active chunker mode from argument, env, or settings."""
    mode = chunker_mode or os.getenv("CHUNKER_MODE") or settings.CHUNKER_MODE
    if mode not in VALID_CHUNKER_MODES:
        raise ValueError(
            f"Unknown CHUNKER_MODE={mode!r}; expected one of {VALID_CHUNKER_MODES}"
        )
    return mode


def pipeline_fingerprint(chunker_mode: str | None = None) -> dict:
    """Configuration/version identity for reusable parser output."""
    mode = resolve_chunker_mode(chunker_mode)
    if mode == "structural_k2_v2":
        chunker_fp: dict[str, Any] = {
            "mode": "structural_k2_v2",
            "target_chars": DEFAULT_TARGET_CHARS,
            "soft_max_chars": DEFAULT_SOFT_MAX_CHARS,
            "intro_max_chars": DEFAULT_INTRO_MAX_CHARS,
            "prefix_mode": "article_title",
            "md_table_headers": "v1",
        }
    else:
        chunker_fp = {
            "max_tokens": CHUNKER_MAX_TOKENS,
            "merge_peers": CHUNKER_MERGE_PEERS,
            "tokenizer": "docling-core default (version pinned in fingerprint)",
        }
    return {
        "pipeline": PIPELINE_VERSION,
        "parser": PARSER_VERSION,
        "packages": {
            p: version(p)
            for p in ("docling", "docling-core", "transformers", "tokenizers")
        },
        "chunker": chunker_fp,
        "cleaning": {
            "noise": _NOISE_PATTERNS.pattern,
            "policy": "whole-line-boilerplate-only",
            "bbox": MIN_BBOX_HEIGHT,
        },
    }


def _dict_to_document(d: dict) -> Document:
    return Document(page_content=d["page_content"], metadata=d.get("metadata") or {})


class DocumentProcessor:
    """
    File processor with BBox coordinate extraction for visualisation.
    Uses Docling for structural parsing.
    """

    def __init__(
        self,
        headers: Optional[
            List[Tuple[str, str]]
        ] = None,  # Deprecated, kept for interface compat
        chunk_size: Optional[int] = None,  # Deprecated
        chunker_mode: Optional[str] = None,
    ):
        self.cache_dir = Path(settings.CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._chunker_mode = resolve_chunker_mode(chunker_mode)

        # Lazy Docling initialisation
        self._docling = DocumentConverter()
        from docling_core.transforms.chunker import HybridChunker

        self._chunker = HybridChunker(
            max_tokens=CHUNKER_MAX_TOKENS, merge_peers=CHUNKER_MERGE_PEERS
        )

    @property
    def chunker_mode(self) -> str:
        # Support instances created via __new__ in unit tests without __init__.
        return resolve_chunker_mode(getattr(self, "_chunker_mode", None))

    @chunker_mode.setter
    def chunker_mode(self, value: Optional[str]) -> None:
        self._chunker_mode = resolve_chunker_mode(value)

    # ---------- public methods ----------

    def validate_files(self, files: Iterable[FileLike]) -> None:
        """Check total size of files being processed."""
        total = 0
        for f in files:
            size = self._safe_sizeof(f)
            if size is None:
                continue
            total += size

        if total and total > settings.MAX_TOTAL_SIZE:
            raise ValueError(
                f"Total size exceeds {settings.MAX_TOTAL_SIZE // 1024 // 1024}MB limit "
                f"({total // 1024 // 1024}MB provided)."
            )

    def process(
        self, files: Iterable[FileLike], *, strict: bool = False
    ) -> List[Document]:
        """Process files with caching."""
        files = list(files)
        self.validate_files(files)
        self.processing_report: list[ProcessingResult] = []

        all_chunks: List[Document] = []
        # Dedup identity includes source, content and structural/page location.
        seen_chunk_keys: set[tuple[str, str, str]] = set()
        # Per-source 0-based sequential counter. Assigned AFTER dedup so ids are
        # contiguous and stable per source (no gaps from dropped duplicates).
        # Powers RRF fusion / dedup (passage_identity) and range queries
        # (query_chunks_by_range). Kept an int.
        source_chunk_counter: dict[str, int] = {}

        for file_obj in files:
            display_name = getattr(file_obj, "name", str(file_obj))
            try:
                stream, display_name = self._get_stream_and_name(file_obj)

                # File hash for cache key
                file_hash = self._hash_bytes_stream(stream)
                cache_path = self._cache_path_for(
                    f"{file_hash}:{self._suffix_from_name(display_name)}"
                )

                if self._is_cache_valid(cache_path):
                    logger.info(f"[cache] {display_name}")
                    try:
                        chunks = self._load_from_cache(cache_path)
                    except (ValueError, KeyError, TypeError, OSError):
                        chunks = []
                else:
                    chunks = []
                if strict and any(
                    ch.metadata.get("type") == "fallback_lxml" for ch in chunks
                ):
                    # Older/non-strict caches must not prevent parser recovery.
                    chunks = []
                if not chunks:
                    logger.info(f"[process] {display_name}")
                    stream.seek(0)
                    chunks = self._convert_and_extract(stream, display_name, file_hash)
                    # Do not cache an empty result: it most likely came from a
                    # Docling conversion error (_convert_and_extract returns []
                    # on exception). Caching [] for CACHE_EXPIRE_DAYS would make
                    # a reindex silently skip the document until the cache
                    # expires. A genuinely empty document is harmless to re-parse.
                    if chunks and not any(
                        ch.metadata.get("type") == "fallback_lxml" for ch in chunks
                    ):
                        self._save_to_cache(chunks, cache_path)
                    else:
                        logger.warning(
                            f"[no-cache] empty or degraded result for {display_name}"
                        )

                if not chunks:
                    raise ProcessingError(f"{display_name}: no chunks produced")
                if strict and any(
                    ch.metadata.get("type") == "fallback_lxml" for ch in chunks
                ):
                    raise ProcessingError(
                        f"{display_name}: degraded DOCX fallback is not permitted in strict indexing"
                    )
                retained = 0

                # Bind source for fresh AND cached chunks before deduplication.
                for ch in chunks:
                    ch.metadata["source"] = display_name
                    source = ch.metadata.get("source", display_name)
                    key = (
                        source,
                        hashlib.sha256(ch.page_content.encode("utf-8")).hexdigest(),
                        json.dumps(
                            {
                                k: ch.metadata[k]
                                for k in ("page_no", "bbox", "doc_item_refs")
                                if k in ch.metadata
                            },
                            sort_keys=True,
                        ),
                    )
                    if key not in seen_chunk_keys:
                        cid = source_chunk_counter.get(source, 0)
                        ch.metadata["chunk_id"] = cid
                        source_chunk_counter[source] = cid + 1
                        all_chunks.append(ch)
                        seen_chunk_keys.add(key)
                        retained += 1
                self.processing_report.append(ProcessingResult(display_name, retained))

            except Exception as e:
                self.processing_report.append(
                    ProcessingResult(str(display_name), 0, str(e))
                )
                logger.error(
                    f"Failed to process '{getattr(file_obj, 'name', str(file_obj))}': {e}",
                    exc_info=True,
                )
                continue

        if strict:
            failures = [r for r in self.processing_report if r.error]
            if failures:
                raise ProcessingError(
                    "Required documents failed: "
                    + "; ".join(f"{r.source}: {r.error}" for r in failures)
                )
        logger.info(f"Total unique chunks: {len(all_chunks)}")
        return all_chunks

    # ---------- conversion and extraction ----------

    def _convert_and_extract(
        self, stream: io.BufferedIOBase, source_name: str, file_hash: str
    ) -> List[Document]:
        """Convert via Docling and extract structural chunks."""
        import tempfile

        # Parser IR has a separate identity from chunker/cleaning configuration.
        from docling_core.types.doc import DoclingDocument

        suffix = self._suffix_from_name(source_name)
        stream.seek(0)
        raw_bytes = stream.read()
        stream.seek(0)

        if self.chunker_mode == "structural_k2_v2" and suffix in (".md", ".txt"):
            paragraphs = paragraphs_from_text(raw_bytes.decode("utf-8"), wrapped=False)
            docs = build_structural_documents(source_name, paragraphs)
            annotate_article_parts(docs)
            return docs

        ir_key = hashlib.sha256(
            json.dumps(
                {
                    "input": file_hash,
                    "format": suffix,
                    "parser_schema": PARSER_VERSION,
                    "docling": version("docling"),
                    "docling_core": version("docling-core"),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        ir_dir = self.cache_dir / "ir"
        ir_dir.mkdir(parents=True, exist_ok=True)
        ir_path = ir_dir / f"{ir_key}.json"
        if ir_path.exists():
            try:
                parsed = DoclingDocument.model_validate_json(
                    ir_path.read_text(encoding="utf-8")
                )
            except (ValueError, OSError):
                logger.warning(
                    f"Invalid structured cache for {source_name}; parsing again"
                )
            else:
                return self._process_docling_document(
                    parsed, source_name, raw_bytes=raw_bytes
                )

        # Docling requires a file on disk
        with tempfile.NamedTemporaryFile(delete=True, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp.flush()

            # Convert
            try:
                res = self._docling.convert(tmp.name)
            except Exception as e:
                logger.error(f"Docling conversion failed for {source_name}: {e}")
                if source_name.lower().endswith(".docx"):
                    return self._fallback_docx(stream, source_name)
                return []

            status = getattr(res.status, "value", res.status)
            if status != "success" or res.errors:
                raise ProcessingError(
                    f"{source_name}: conversion status={status}, errors={len(res.errors)}"
                )
            # Only complete conversion enters the reusable structural cache.
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=ir_dir, delete=False
            ) as cached:
                pending = Path(cached.name)
                cached.write(res.document.model_dump_json())
            try:
                pending.replace(ir_path)
            finally:
                pending.unlink(missing_ok=True)
            return self._process_docling_document(
                res.document, source_name, raw_bytes=raw_bytes
            )

    def _fallback_docx(
        self, stream: io.BufferedIOBase, source_name: str
    ) -> List[Document]:
        """Extract text directly from DOCX via lxml when Docling fails (broken .rels paths)."""
        import zipfile

        from lxml import etree

        logger.info(f"[fallback] lxml extraction for {source_name}")
        try:
            stream.seek(0)
            z = zipfile.ZipFile(stream)
            tree = etree.fromstring(z.read("word/document.xml"))
            ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            texts = [
                el.text for el in tree.iter(f"{ns}t") if el.text and el.text.strip()
            ]
            full_text = " ".join(texts)
        except Exception as e:
            logger.error(f"Fallback lxml extraction failed for {source_name}: {e}")
            return []

        if not full_text.strip():
            return []

        chunk_size = 800
        words = full_text.split()
        chunks = []
        for i in range(0, len(words), chunk_size):
            text = _clean_noise(" ".join(words[i : i + chunk_size]))
            if not text:
                continue
            chunks.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": source_name,
                        "type": "fallback_lxml",
                        "parent_section": "",
                    },
                )
            )
        logger.info(f"[fallback] {source_name}: {len(chunks)} chunks")
        return chunks

    def _hybrid_chunks(
        self, doc: Any, source: str, *, tables_only: bool = False
    ) -> List[Document]:
        chunks = []
        split_glued_article_headings(doc)
        promote_lost_article_headings(doc)
        demote_fake_law_headings(doc)
        heading_paths = headings_by_ref(doc)
        inline_articles: dict[tuple[str, ...], str] = {}
        number: Optional[str] = None
        for chunk in self._chunker.chunk(doc):
            text = _clean_noise(chunk.text.strip())
            if not text:
                continue
            # The number cut off the previous chunk opens this clause.
            if number:
                text = f"{number}. {text}"
            text, number = split_dangling_number(text)
            if not text:
                continue

            headings = chunk.meta.headings or []
            # HybridChunker drops headings longer than the chunk budget (ТК ст. 351.7).
            if not headings and chunk.meta.doc_items:
                headings = heading_paths.get(chunk.meta.doc_items[0].self_ref, [])
            headings, title_in_text = resolve_inline_article(
                headings, text, inline_articles
            )
            parent_section = headings[-1] if headings else "Document start"
            heading_path = " > ".join(headings) if headings else ""

            meta: dict = {
                "source": source,
                "type": "hybrid_chunk",
                "parent_section": parent_section,
                "heading_path": heading_path,
            }
            if chunk.meta.doc_items:
                refs = [getattr(di, "self_ref", None) for di in chunk.meta.doc_items]
                if all(isinstance(ref, str) for ref in refs):
                    meta["doc_item_refs"] = json.dumps(refs)
                # element_type: propagate Docling structural label (table/text/...)
                # so visual_enrichment can route table chunks (e.g. 29н periodicity,
                # 817н classifier) through the VLM. "table" wins if any item is a table.
                labels = [
                    str(getattr(di, "label", "")).lower() for di in chunk.meta.doc_items
                ]
                if any("table" in lbl for lbl in labels):
                    meta["element_type"] = "table"
                elif labels and labels[0]:
                    meta["element_type"] = labels[0].split(".")[-1]

                if tables_only and meta.get("element_type") != "table":
                    continue

                item = chunk.meta.doc_items[0]
                if hasattr(item, "prov") and item.prov:
                    prov = item.prov[0]
                    if hasattr(prov, "page_no"):
                        meta["page_no"] = prov.page_no
                    if hasattr(prov, "bbox") and prov.bbox:
                        bbox = (
                            prov.bbox.as_tuple()
                            if hasattr(prov.bbox, "as_tuple")
                            else prov.bbox
                        )
                        if abs(bbox[3] - bbox[1]) >= MIN_BBOX_HEIGHT:
                            meta["bbox"] = json.dumps(bbox)
            elif tables_only:
                continue

            if (
                parent_section
                and parent_section != "Document start"
                and not title_in_text
                and not text.startswith(parent_section)
            ):
                embed_text = f"{parent_section}\n{text}"
            else:
                embed_text = text
            chunks.append(Document(page_content=embed_text, metadata=meta))
        # Numbered tables (29н-style) -> one chunk per row with its parent row.
        chunks = explicit_table_chunks(getattr(doc, "tables", None), chunks)
        annotate_article_parts(chunks)
        return chunks

    def _process_structural_k2_v2(
        self, doc: Any, source: str, raw_bytes: bytes | None = None
    ) -> List[Document]:
        if raw_bytes is not None and source.lower().endswith(".pdf"):
            filtered_paras, full_paras = extract_pdf_paragraphs(raw_bytes, doc)
        elif raw_bytes is not None and source.lower().endswith((".md", ".txt")):
            filtered_paras = paragraphs_from_text(
                raw_bytes.decode("utf-8"), wrapped=False
            )
            full_paras = None
        else:
            from docling_core.types.doc import ListItem, TableItem

            lines = []
            for item, _ in doc.iterate_items():
                if isinstance(item, TableItem):
                    continue
                txt = getattr(item, "text", None)
                if not txt:
                    continue
                if isinstance(item, ListItem) and getattr(item, "marker", ""):
                    marker = item.marker.strip()
                    if marker and not txt.lstrip().startswith(marker):
                        txt = f"{marker} {txt}"
                cleaned = _clean_noise(txt)
                if cleaned:
                    lines.append(cleaned)
            filtered_paras = paragraphs_from_text("\n".join(lines), wrapped=False)
            full_paras = None

        text_docs = build_structural_documents(
            source, filtered_paras, full_paragraphs=full_paras
        )
        table_docs: List[Document] = []
        if getattr(doc, "tables", None):
            table_docs = self._hybrid_chunks(doc, source, tables_only=True)
        combined = text_docs + table_docs
        annotate_article_parts(combined)
        return combined

    def _process_docling_document(
        self, doc: Any, source: str, raw_bytes: bytes | None = None
    ) -> List[Document]:
        if self.chunker_mode == "structural_k2_v2":
            return self._process_structural_k2_v2(doc, source, raw_bytes=raw_bytes)
        return self._hybrid_chunks(doc, source)

    # ---------- cache and utilities ----------

    def _cache_path_for(self, file_hash: str) -> Path:
        key = hashlib.sha256(
            (
                file_hash
                + ":"
                + json.dumps(pipeline_fingerprint(self.chunker_mode), sort_keys=True)
            ).encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{key}.json"

    def _save_to_cache(self, chunks: List[Document], cache_path: Path) -> None:
        payload = {
            "schema_version": 2,
            "timestamp": datetime.now().timestamp(),
            "chunks": [
                {
                    "page_content": c.page_content,
                    "metadata": {
                        k: v
                        for k, v in c.metadata.items()
                        if k not in {"source", "chunk_id"}
                    },
                }
                for c in chunks
            ],
        }
        cache_path.write_text(json.dumps(payload, ensure_ascii=False))

    def _load_from_cache(self, cache_path: Path) -> List[Document]:
        raw = json.loads(cache_path.read_text())
        if raw.get("schema_version") != 2:
            raise ValueError(f"unsupported cache schema: {raw.get('schema_version')}")
        return [_dict_to_document(d) for d in raw["chunks"]]

    def _is_cache_valid(self, cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        cache_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
        max_age = timedelta(days=settings.CACHE_EXPIRE_DAYS)
        return cache_age < max_age

    def _safe_sizeof(self, f: FileLike) -> Optional[int]:
        try:
            if isinstance(f, (str, os.PathLike)):
                return Path(f).stat().st_size
            if hasattr(f, "seek") and hasattr(f, "tell"):
                cur = f.tell()
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(cur, os.SEEK_SET)
                return size
        except Exception:
            return None
        return None

    def _get_stream_and_name(self, f: FileLike) -> Tuple[io.BytesIO, str]:
        if isinstance(f, (str, os.PathLike)):
            p = Path(f)
            with open(p, "rb") as fh:
                data = fh.read()
            return io.BytesIO(data), p.name
        if hasattr(f, "read"):
            raw = f.read()
            if isinstance(raw, str):
                raw = raw.encode("utf-8")
            return io.BytesIO(raw), getattr(f, "name", "uploaded_file")
        raise TypeError(f"Unsupported file type: {type(f)}")

    def _hash_bytes_stream(self, stream: io.BytesIO) -> str:
        stream.seek(0)
        h = hashlib.sha256()
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
        stream.seek(0)
        return h.hexdigest()

    def _suffix_from_name(self, name: str) -> str:
        suf = Path(name).suffix.lower()
        return suf if suf else ".bin"
