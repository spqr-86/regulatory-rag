"""Build v3 parent windows and deduplicated full norms offline, without Chroma clients."""

from __future__ import annotations

# ANCHOR: source_docs + read-only SQLite metadata → parent_context.json.
# Monotonic alignment: rollback=0, overlap threshold=0.60. Missing parents are omitted.
# Verbatim neighbouring openings add links; full norms stay source/snapshot-bound.
import argparse
import hashlib
import json
import socket
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.indexing.evidence_structure import (
    DocumentStructure,
    norm_structure_issues,
)  # noqa: E402
from src.indexing.parent_context import (  # noqa: E402
    SIDECAR_NAME,
    ParentEntry,
    ParentSidecar,
    ParentWindow,
    StoredNorm,
    parent_window,
    snapshot_hash,
)
from src.indexing.parent_rule import build_rule_features  # noqa: E402
from src.indexing.parents.align import AlignInput, align_document  # noqa: E402
from src.indexing.parents.chunkers import (
    paragraphs_from_text,
    parse_units,
)  # noqa: E402
from src.indexing.parents.links import (  # noqa: E402
    linked_norms,
    referencing_follower,
)
from src.indexing.parents.norms import Norm  # noqa: E402


def build_entry(
    meta: dict, norms: list[Norm], anchor: Norm, digest: str
) -> ParentEntry:
    body = meta["chroma:document"]
    heading = meta.get("parent_section", "")
    if heading and body.startswith(heading):
        body = body[len(heading) :].lstrip("\n ")
    parents = linked_norms(body, norms, anchor)
    followers = (referencing_follower(n, norms) for n in parents)
    parents += tuple(dict.fromkeys(f for f in followers if f and f not in parents))
    primary = parents[0]
    window = parent_window(primary, meta["chroma:document"])
    return ParentEntry(
        parent_id=primary.id,
        text=window,
        snapshot_sha256=digest,
        truncated=len(window) < len(primary.text),
        rule=build_rule_features(meta, meta["chroma:document"], primary, window),
        related_parents=[
            ParentWindow(
                parent_id=n.id,
                text=(text := parent_window(n, meta["chroma:document"])),
                truncated=len(text) < len(n.text),
            )
            for n in parents[1:]
        ],
    )


def build_sidecar(
    snapshot: Path,
    source_docs: Path,
    *,
    structures: list[DocumentStructure] | None = None,
) -> ParentSidecar:
    digest = snapshot_hash(snapshot)
    grouped = defaultdict(list)
    rows = defaultdict(dict)
    with sqlite3.connect(
        f"{(snapshot / 'chroma.sqlite3').resolve().as_uri()}?mode=ro", uri=True
    ) as con:
        for i, key, value in con.execute(
            "select id,key,coalesce(string_value,cast(int_value as text)) from embedding_metadata "
            "where key in ('source','chunk_id','chroma:document','parent_section','article','part','heading_path','type','element_type','table_row_id','parent_id','corpus_role') order by id"
        ):
            rows[i][key] = value
    for meta in rows.values():
        if meta.get("corpus_role") in ("catalog", "catalog_summary"):
            continue
        if all(k in meta for k in ("source", "chunk_id", "chroma:document")):
            grouped[meta["source"]].append(meta)
    entries, stored, source_hashes, findings = {}, {}, {}, {}
    prepared = {d.source: d for d in structures} if structures is not None else None
    for source, chunks in sorted(grouped.items()):
        # Resolve only files directly inside the supplied source directory.
        if Path(source).name != source:
            continue
        path = source_docs / source
        if prepared is not None:
            document = prepared[source]
            source_hashes[source] = document.source_sha256
            findings[source] = {
                n.parent_id: list(issues)
                for n in document.norms
                if (issues := norm_structure_issues(document, n))
            }
            norms = [
                Norm(source, n.kind, n.number, tuple(n.text.splitlines()), i)
                for i, n in enumerate(document.norms)
            ]
        else:
            if not path.is_file() or path.suffix.lower() not in (".md", ".txt", ".pdf"):
                continue
            source_hashes[source] = hashlib.sha256(path.read_bytes()).hexdigest()
            if path.suffix.lower() == ".pdf":
                import pymupdf

                with pymupdf.open(path) as pdf:
                    text = "\n".join(page.get_text() for page in pdf)
            else:
                text = path.read_text(encoding="utf-8")
            paras = paragraphs_from_text(text, wrapped=path.suffix.lower() == ".pdf")
            norms = [
                Norm(source, unit.kind, unit.number, tuple(unit.paragraphs), i)
                for i, unit in enumerate(parse_units(paras))
            ]
        stored[source] = {
            n.id: StoredNorm(kind=n.kind, number=n.number, text=n.text) for n in norms
        }
        chunks.sort(key=lambda meta: int(meta["chunk_id"]))
        norms_by_id = {n.id: n for n in norms}
        has_born_parents = any(meta.get("parent_id") in norms_by_id for meta in chunks)
        if has_born_parents:
            entries[source] = {
                str(meta["chunk_id"]): build_entry(
                    meta, norms, norms_by_id[meta["parent_id"]], digest
                )
                for meta in chunks
                if meta.get("element_type") != "table"
                and meta.get("parent_id") in norms_by_id
            }
        else:
            inputs = []
            for meta in chunks:
                body = meta["chroma:document"]
                heading = meta.get("parent_section", "")
                if heading and body.startswith(heading):
                    body = body[len(heading) :].lstrip("\n ")
                inputs.append(
                    AlignInput(
                        body,
                        meta.get("article", ""),
                        meta.get("part", ""),
                        meta.get("heading_path", ""),
                    )
                )
            aligned = align_document(inputs, norms, rollback=0, threshold=0.60)
            entries[source] = {
                str(meta["chunk_id"]): build_entry(
                    meta, norms, alignment.parent, digest
                )
                for meta, alignment in zip(chunks, aligned)
                if alignment.parent is not None
            }
        if (
            prepared is None
            and hashlib.sha256(path.read_bytes()).hexdigest() != source_hashes[source]
        ):
            raise RuntimeError(f"Source changed while building sidecar: {source}")
    if snapshot_hash(snapshot) != digest:
        raise RuntimeError("Snapshot changed while building parent sidecar")
    return ParentSidecar(
        version=3,
        snapshot_sha256=digest,
        entries=entries,
        norms=stored,
        source_sha256=source_hashes,
        norm_structure_issues=findings,
    )


def save_sidecar(result: ParentSidecar, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    temporary.replace(destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--source-docs", type=Path, default=Path("source_docs"))
    parser.add_argument(
        "--output", type=Path, help="External sidecar path; default: inside snapshot"
    )
    args = parser.parse_args()

    def offline(*args, **kwargs):
        raise RuntimeError("Network is disabled during parent sidecar build")

    socket.socket = offline
    socket.create_connection = offline
    result = build_sidecar(args.snapshot, args.source_docs)
    destination = args.output or args.snapshot / SIDECAR_NAME
    save_sidecar(result, destination)
    print(
        json.dumps(
            {
                "path": str(destination),
                "parents": sum(len(v) for v in result.entries.values()),
                "sources": len(result.entries),
                "version": result.version,
                "full_norms": sum(len(v) for v in result.norms.values()),
                "snapshot_sha256": result.snapshot_sha256,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
