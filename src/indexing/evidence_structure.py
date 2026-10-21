"""Offline structural evidence prepared for every newly indexed source file."""

from __future__ import annotations

# ANCHOR: source bytes → source-hashed legal units with exact partition offsets.
# Article siblings stay one selection group; table rows repeat known headers.
# Unknown headers, flattened PDF tables and oversize paragraphs require review.
# No character slicing to satisfy a cap, no network, no changes to indexed chunks.
import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.indexing.parent_evidence import SELECTOR_MAX_CHARS, extract_document_title
from src.indexing.parents.chunkers import paragraphs_from_text, parse_units

STRUCTURE_VERSION = "evidence-structure-v1"
STRUCTURE_FILE = "evidence-structure.json"
_PART = re.compile(r"^(\d+(?:\.\d+)*)\.\s+\S")
_DIVIDER = re.compile(r"^\s*\|\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|\s*$")


class StructurePart(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    kind: Literal[
        "whole_norm", "article_part", "table_header", "table_row", "shared_context"
    ]
    number: str = ""
    context: str = ""
    headers_known: bool = True
    oversized: bool = False
    keep_together: bool = True


class StructuredNorm(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    parent_id: str
    kind: str
    number: str
    text: str
    sha256: str
    parts: tuple[StructurePart, ...]

    @model_validator(mode="after")
    def complete_partition(self):
        if (
            not self.parts
            or self.parts[0].start != 0
            or self.parts[-1].end != len(self.text)
            or any(a.end != b.start for a, b in zip(self.parts, self.parts[1:]))
            or any(p.end <= p.start for p in self.parts)
            or self.sha256 != hashlib.sha256(self.text.encode()).hexdigest()
        ):
            raise ValueError(
                "Structural parts must cover the whole stored norm exactly"
            )
        return self


class DocumentStructure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    source: str
    source_sha256: str
    title: str | None
    status: Literal["ready", "needs_review"]
    issues: tuple[str, ...]
    norms: tuple[StructuredNorm, ...]


class StructureBundle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    version: Literal["evidence-structure-v1"]
    snapshot_sha256: str | None
    documents: tuple[DocumentStructure, ...]


def load_bound_structure(path: Path, sidecar) -> dict[str, StructuredNorm]:
    """Reject another source edition/snapshot before preparing paid requests."""
    bundle = StructureBundle.model_validate_json(path.read_bytes())
    if bundle.snapshot_sha256 != sidecar.snapshot_sha256:
        raise ValueError("Structure belongs to another snapshot")
    if len({d.source for d in bundle.documents}) != len(bundle.documents):
        raise ValueError("Duplicate structure source")
    if {d.source for d in bundle.documents} != set(sidecar.norms):
        raise ValueError("Structure source set differs from parent sidecar")
    norms = {}
    for document in bundle.documents:
        if sidecar.source_sha256.get(document.source) != document.source_sha256:
            raise ValueError("Structure source hash differs from parent sidecar")
        expected = sidecar.norms[document.source]
        if {n.parent_id for n in document.norms} != set(expected):
            raise ValueError("Structure norm set differs from parent sidecar")
        for norm in document.norms:
            stored = expected[norm.parent_id]
            if (norm.kind, norm.number, norm.text) != (
                stored.kind,
                stored.number,
                stored.text,
            ):
                raise ValueError("Structural text differs from parent sidecar")
            norms[norm.parent_id] = norm
    return norms


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def split_structure(
    text: str, kind: str, *, max_chars=SELECTOR_MAX_CHARS
) -> tuple[StructurePart, ...]:
    """Partition at legal/paragraph/Markdown-row boundaries, preserving every byte.

    Context prefixes are separate from canonical offset spans. They may repeat
    headers, never replace source text. A cap cannot prove semantic independence:
    article siblings and non-table prose remain a keep-together group.
    """
    if not text or max_chars <= 0:
        raise ValueError("Nonempty text and a positive limit are required")
    lines = text.splitlines(keepends=True)
    offsets, cursor = [], 0
    for line in lines:
        offsets.append(cursor)
        cursor += len(line)
    offsets.append(len(text))
    table_headers = {
        i - 1
        for i in range(1, len(lines))
        if _DIVIDER.match(lines[i].strip()) and lines[i - 1].lstrip().startswith("|")
    }
    if not table_headers and len(text) <= max_chars:
        return (StructurePart(start=0, end=len(text), kind="whole_norm"),)
    heading = lines[0] if kind == "article" else ""
    parts = []

    def append(
        start,
        end,
        role,
        *,
        number="",
        context="",
        headers_known=True,
        keep_together=True,
    ):
        if end > start:
            parts.append(
                StructurePart(
                    start=start,
                    end=end,
                    kind=role,
                    number=number,
                    context=context,
                    headers_known=headers_known,
                    keep_together=keep_together,
                    oversized=end - start + len(context) > max_chars,
                )
            )

    # Markdown tables are processed row by row. Everything outside a table is
    # shared context, including notes before/after it; it cannot be scored away.
    if table_headers:
        i = 0
        while i < len(lines):
            if i in table_headers:
                header = lines[i] + lines[i + 1]
                columns = _cells(lines[i])
                known = any(re.search(r"[A-Za-zА-Яа-яЁё]", c) for c in columns)
                append(offsets[i], offsets[i + 2], "table_header", headers_known=known)
                i += 2
                group = ""
                while (
                    i < len(lines)
                    and lines[i].lstrip().startswith("|")
                    and i not in table_headers
                ):
                    cells = _cells(lines[i])
                    if cells and cells[0]:
                        group = cells[0]
                    prefix = header + (
                        f"Группа строки: {group}\n"
                        if group and cells and not cells[0]
                        else ""
                    )
                    append(
                        offsets[i],
                        offsets[i + 1],
                        "table_row",
                        context=prefix,
                        headers_known=known and len(cells) == len(columns),
                        keep_together=False,
                    )
                    i += 1
            else:
                append(offsets[i], offsets[i + 1], "shared_context")
                i += 1
        return tuple(parts)
    starts = (
        [
            (i, match.group(1))
            for i, line in enumerate(lines)
            if (match := _PART.match(line))
        ]
        if kind == "article"
        else []
    )
    if starts:
        append(0, offsets[starts[0][0]], "shared_context")
        for index, (i, number) in enumerate(starts):
            end_i = starts[index + 1][0] if index + 1 < len(starts) else len(lines)
            # A long list can span several windows. Repeat its introduction and
            # keep every sibling tied to the same norm; no independent selection.
            start_i, prefix = i, heading
            for j in range(i + 1, end_i):
                if offsets[j + 1] - offsets[start_i] + len(prefix) > max_chars:
                    append(
                        offsets[start_i],
                        offsets[j],
                        "article_part",
                        number=number,
                        context=prefix,
                    )
                    start_i, prefix = j, heading + lines[i]
            append(
                offsets[start_i],
                offsets[end_i],
                "article_part",
                number=number,
                context=prefix,
            )
    else:
        for i in range(len(lines)):
            append(offsets[i], offsets[i + 1], "shared_context")
    return tuple(parts)


def build_document_structure(
    path: Path, *, max_chars=SELECTOR_MAX_CHARS
) -> DocumentStructure:
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    issues = []
    if path.suffix.lower() == ".pdf":
        import pymupdf

        try:
            with pymupdf.open(stream=payload, filetype="pdf") as pdf:
                pages = [page.get_text() for page in pdf]
        except (pymupdf.FileDataError, ValueError):
            return DocumentStructure(
                source=path.name,
                source_sha256=digest,
                title=None,
                status="needs_review",
                issues=("structure_extraction_failed",),
                norms=(),
            )
        text = "\n".join(pages)
        cover = pages[0] if pages else ""
    elif path.suffix.lower() in (".md", ".txt"):
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError:
            return DocumentStructure(
                source=path.name,
                source_sha256=digest,
                title=None,
                status="needs_review",
                issues=("structure_extraction_failed",),
                norms=(),
            )
        cover = text[:8000]
    else:
        return DocumentStructure(
            source=path.name,
            source_sha256=digest,
            title=None,
            status="needs_review",
            issues=("unsupported_structure_format",),
            norms=(),
        )
    title = extract_document_title(
        cover, allow_fragment=path.name.casefold().startswith("статья ")
    )
    if not title:
        issues.append("missing_document_title")
    units = parse_units(
        paragraphs_from_text(text, wrapped=path.suffix.lower() == ".pdf")
    )
    norms = []
    for index, unit in enumerate(units):
        body = "\n".join(unit.paragraphs)
        parts = split_structure(body, unit.kind, max_chars=max_chars)
        norms.append(
            StructuredNorm(
                parent_id=f"{path.name}::{unit.kind}:{unit.number}:{index}",
                kind=unit.kind,
                number=unit.number,
                text=body,
                sha256=hashlib.sha256(body.encode()).hexdigest(),
                parts=parts,
            )
        )
        if any(p.oversized for p in parts):
            issues.append("oversized_structural_part")
        if any(not p.headers_known for p in parts):
            issues.append("unknown_table_headers")
        if (
            unit.kind == "appendix"
            and path.suffix.lower() == ".pdf"
            and len(body) > max_chars
        ):
            issues.append("flattened_pdf_appendix")
    if not any(n.kind in ("article", "item") for n in norms):
        issues.append("unrecognized_legal_structure")
    if not norms:
        issues.append("empty_structure")
    if path.read_bytes() != payload:
        raise ValueError(f"Source changed while preparing structure: {path.name}")
    return DocumentStructure(
        source=path.name,
        source_sha256=digest,
        title=title,
        status="needs_review" if issues else "ready",
        issues=tuple(dict.fromkeys(issues)),
        norms=tuple(norms),
    )


def write_structure_bundle(
    documents: list[DocumentStructure],
    destination: Path,
    *,
    snapshot_sha256: str | None = None,
) -> dict:
    if len({d.source for d in documents}) != len(documents):
        raise ValueError("Duplicate source basenames")
    payload = {
        "version": STRUCTURE_VERSION,
        "snapshot_sha256": snapshot_sha256,
        "documents": [d.model_dump(mode="json") for d in documents],
    }
    data = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode()
    path = destination / STRUCTURE_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return {
        "version": STRUCTURE_VERSION,
        "file": STRUCTURE_FILE,
        "sha256": hashlib.sha256(data).hexdigest(),
        "documents": len(documents),
        "ready": sum(d.status == "ready" for d in documents),
        "needs_review": sum(d.status == "needs_review" for d in documents),
        "issues": {d.source: list(d.issues) for d in documents if d.issues},
    }


def norm_structure_issues(
    document: DocumentStructure, norm: StructuredNorm
) -> tuple[str, ...]:
    """Findings belong to their exact norm, so unrelated good units stay usable."""
    issues = []
    if any(p.oversized for p in norm.parts):
        issues.append("oversized_structural_part")
    if any(not p.headers_known for p in norm.parts):
        issues.append("unknown_table_headers")
    if (
        norm.kind == "appendix"
        and "flattened_pdf_appendix" in document.issues
        and len(norm.text) > SELECTOR_MAX_CHARS
    ):
        issues.append("flattened_pdf_appendix")
    if "unrecognized_legal_structure" in document.issues:
        issues.append("unrecognized_legal_structure")
    return tuple(issues)
