"""Prepare source-bound full legal units before experimental relevance selection."""

from __future__ import annotations

# ANCHOR: raw retrieval + v3 full norms + source-hashed titles → evidence units.
# No clipping/packing/network here. Unknown, table, stale and oversized evidence
# survives selection explicitly; callers must refuse overflowing generator contexts.
import copy
import hashlib
import re

from pydantic import BaseModel, ConfigDict, Field

from src.indexing.parent_context import ParentSidecar, ParentText, parent_text_passage
from src.indexing.parent_rule import metadata_hash

EVIDENCE_VERSION = "full-norm-evidence-v1"
SELECTOR_MAX_CHARS = 12000


class DocumentTitle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    title: str = Field(min_length=1, max_length=2000)
    source_sha256: str = Field(min_length=1)


def extract_document_title(text: str, *, allow_fragment: bool = False) -> str | None:
    """Extract a verbatim document header, never infer a title from a legal unit.

    Supports Markdown H1 and common Russian PDF cover headers. Unknown layouts
    return None for audit/manual curation; this is not a universal PDF parser.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    if lines[0].startswith("# "):
        title = lines[0][2:].strip()
        return title if 0 < len(title) <= 2000 else None
    if allow_fragment and re.match(r"Статья\s+\d", lines[0]):
        header = []
        for line in lines:
            if re.match(r"(?:\(|\d+\.)", line):
                break
            header.append(line)
        title = " ".join(header)
        return title if 0 < len(title) <= 2000 else None
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if re.match(
                r"(?:\d{1,2} [а-яё]+ \d{4} года|МИНИСТЕРСТВО |ПРАВИТЕЛЬСТВО |"
                r"Федеральный закон от |ТРУДОВОЙ КОДЕКС)",
                line,
            )
        ),
        None,
    )
    if start is None:
        return None
    header = []
    for line in lines[start:]:
        if re.match(
            r"(?:Список изменяющих|Принят\b|Одобрен\b|В соответствии\b|"
            r"Настоящий\b|Глава\b|Статья\b|\d+\.)",
            line,
        ):
            break
        header.append(line)
    title = " ".join(header)
    return title if 0 < len(title) <= 2000 else None


def _table(meta: dict, text: str) -> bool:
    return (
        meta.get("element_type") in ("table", "table_row")
        or meta.get("table_row_id") is not None
        or any(line.lstrip().startswith("|") for line in text.splitlines())
    )


def _address(kind: str, number: str, text: str) -> str:
    if kind == "article":
        first = text.splitlines()[0].strip()
        if re.match(rf"Статья\s+{re.escape(number)}(?:\.|\s|$)", first):
            return first
        return f"Статья {number}"
    if kind == "item":
        return f"Пункт {number}"
    if kind == "appendix":
        return f"Приложение {number}".strip()
    return "Преамбула"


def _decorate(passage, title, known_title, reasons, *, max_chars):
    result = copy.deepcopy(passage)
    meta = result.setdefault("metadata", {})
    if not known_title:
        reasons = [*reasons, "missing_document_title"]
    if len(result.get("text", "")) > max_chars:
        reasons = [*reasons, "oversize"]
    if _table(meta, result.get("text", "")):
        reasons = [*reasons, "table"]
    meta.update(
        document_title=title,
        selector_eligible=not reasons,
        selector_keep_reasons=list(dict.fromkeys(reasons)),
        evidence_version=EVIDENCE_VERSION,
    )
    return result


def build_evidence(
    passages: list[dict],
    sidecar: ParentSidecar,
    *,
    titles: dict[str, DocumentTitle] | None = None,
    max_chars: int = SELECTOR_MAX_CHARS,
) -> list[dict]:
    """Return complete linked norms plus originals without proven replacement.

    The caller binds sidecar.snapshot_sha256 to retrieval once per batch. Full
    means the stored parsed norm, not a claim that PDF extraction is error-free.
    Tables retain their indexed row/column labels instead of being flattened away.
    Large norms remain intact and bypass the selector until structural splitting
    has independent coverage checks. Output order follows retrieval, not gold data.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    titles = titles or {}
    for source, title in titles.items():
        if sidecar.source_sha256.get(source) != title.source_sha256:
            raise ValueError(f"Document title does not match sidecar source: {source}")
    result: list[dict] = []
    parents: dict[tuple[str, str], dict] = {}
    for passage in passages:
        meta = passage.get("metadata") or {}
        source = meta.get("source") or passage.get("doc_id", "")
        cid = passage.get("chunk_id", meta.get("chunk_id"))
        catalog_title = titles.get(source)
        title = catalog_title.title if catalog_title else source
        entry = sidecar.entries.get(source, {}).get(str(cid))
        bound = (
            sidecar.version == 3
            and entry is not None
            and entry.rule is not None
            and entry.rule.child_sha256
            == hashlib.sha256(passage.get("text", "").encode()).hexdigest()
            and entry.rule.metadata_sha256 == metadata_hash(meta)
        )
        if (
            not bound
            or not entry.rule.preserves_child
            or _table(meta, passage.get("text", ""))
        ):
            child = copy.deepcopy(passage)
            child["metadata"] = {**meta, "parent_complete": False}
            reasons = ["unproven_replacement" if bound else "unbound_child"]
            result.append(
                _decorate(
                    child, title, bool(catalog_title), reasons, max_chars=max_chars
                )
            )
        if not bound:
            continue
        for window in (entry, *entry.related_parents):
            key = (source, window.parent_id)
            if key in parents:
                existing = parents[key]["metadata"]
                children = existing["child_chunk_ids"]
                if cid not in children:
                    children.append(cid)
                if _table(meta, passage.get("text", "")):
                    existing["selector_eligible"] = False
                    if "table_parent" not in existing["selector_keep_reasons"]:
                        existing["selector_keep_reasons"].append("table_parent")
                continue
            norm = sidecar.norms[source][window.parent_id]
            read = ParentText(
                source,
                window.parent_id,
                norm.kind,
                norm.number,
                norm.text,
                True,
                "full_norm",
            )
            parent = parent_text_passage(passage, read)
            parent_meta = parent["metadata"]
            # The child section/part is not the title/address of its full parent.
            heading = _address(norm.kind, norm.number, norm.text)
            parent_meta.update(
                parent_section=heading, heading_path=f"{title} > {heading}"
            )
            for name in ("table_row_id", "element_type"):
                parent_meta.pop(name, None)
            reasons = list(
                sidecar.norm_structure_issues.get(source, {}).get(window.parent_id, [])
            )
            if _table(meta, passage.get("text", "")):
                reasons.append("table_parent")
            parent = _decorate(
                parent, title, bool(catalog_title), reasons, max_chars=max_chars
            )
            parents[key] = parent
            result.append(parent)
    return result
