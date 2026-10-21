"""Offline corpus coverage audit and source-hashed document title catalog."""

from __future__ import annotations

# ANCHOR: read-only SQLite + matching v3 sidecar/source bytes → coverage, no LLM.
import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

from eval.parent_react_probe import write_json
from src.indexing.parent_context import ParentSidecar, snapshot_hash
from src.indexing.parent_evidence import (
    EVIDENCE_VERSION,
    SELECTOR_MAX_CHARS,
    DocumentTitle,
    build_evidence,
    extract_document_title,
)


def snapshot_passages(snapshot: Path) -> list[dict]:
    rows: dict[int, dict] = {}
    with sqlite3.connect(
        f"{(snapshot / 'chroma.sqlite3').resolve().as_uri()}?mode=ro", uri=True
    ) as con:
        for index, key, string, integer, floating in con.execute(
            "select id,key,string_value,int_value,float_value from embedding_metadata order by id,key"
        ):
            rows.setdefault(index, {})[key] = (
                string
                if string is not None
                else integer if integer is not None else floating
            )
    return [
        {
            "chunk_id": meta["chunk_id"],
            "text": meta["chroma:document"],
            "metadata": {k: v for k, v in meta.items() if k != "chroma:document"},
        }
        for meta in rows.values()
        if all(k in meta for k in ("source", "chunk_id", "chroma:document"))
    ]


def source_titles(sidecar: ParentSidecar, source_docs: Path):
    titles, missing = {}, {}
    for source, expected_hash in sidecar.source_sha256.items():
        if Path(source).name != source:
            raise ValueError("Source must be a basename")
        path = source_docs / source
        if not path.is_file():
            missing[source] = "source_missing"
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_hash:
            raise ValueError(f"Source differs from sidecar: {source}")
        if path.suffix.lower() == ".pdf":
            import pymupdf

            with pymupdf.open(path) as pdf:
                text = pdf[0].get_text() if len(pdf) else ""
        else:
            text = path.read_text(encoding="utf-8")[:8000]
        title = extract_document_title(
            text, allow_fragment=source.casefold().startswith("статья ")
        )
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed while reading title: {source}")
        if title:
            titles[source] = DocumentTitle(title=title, source_sha256=digest)
        else:
            missing[source] = "unrecognized_document_header"
    return titles, missing


def audit(passages, sidecar, titles):
    sources, parents = {}, {}
    for passage in passages:
        source = passage["metadata"]["source"]
        stats = sources.setdefault(source, Counter())
        stats["indexed_chunks"] += 1
        prepared = build_evidence([passage], sidecar, titles=titles)
        if not any(p["metadata"].get("parent_id") for p in prepared):
            stats["without_bound_parent"] += 1
        if any(
            p["text"] == passage["text"] and not p["metadata"].get("parent_id")
            for p in prepared
        ):
            stats["original_preserved"] += 1
        for unit in prepared:
            meta = unit["metadata"]
            if meta.get("parent_id"):
                key = (source, meta["parent_id"])
                previous = parents.get(key, {})
                reasons = sorted(
                    set(previous.get("keep_reasons", []))
                    | set(meta["selector_keep_reasons"])
                )
                parents[key] = {
                    "source": source,
                    "parent_id": meta["parent_id"],
                    "chars": len(unit["text"]),
                    "selector_eligible": not reasons,
                    "keep_reasons": reasons,
                }
        if "table" in prepared[0]["metadata"]["selector_keep_reasons"]:
            stats["table_chunks_preserved"] += 1
    norms = Counter()
    oversized = []
    for source, stored in sidecar.norms.items():
        for pid, norm in stored.items():
            norms[norm.kind] += 1
            if len(norm.text) > SELECTOR_MAX_CHARS:
                oversized.append(
                    {
                        "source": source,
                        "parent_id": pid,
                        "kind": norm.kind,
                        "chars": len(norm.text),
                    }
                )
    totals = sum(sources.values(), Counter())
    return {
        "evidence_version": EVIDENCE_VERSION,
        "scope": "All indexed chunks and parsed norms in this frozen snapshot; not all future documents",
        "snapshot_sha256": sidecar.snapshot_sha256,
        "summary": {
            **dict(totals),
            "sources": len(sources),
            "titled_sources": len(titles),
            "stored_norms_by_kind": dict(norms),
            "oversized_stored_norms": len(oversized),
            "unique_linked_norms": len(parents),
            "selector_eligible_linked_norms": sum(
                p["selector_eligible"] for p in parents.values()
            ),
            "paid_calls": 0,
        },
        "sources": sources,
        "oversized_norms": sorted(
            oversized, key=lambda row: (-row["chars"], row["parent_id"])
        ),
        "forced_keep_linked_norms": [
            p for p in parents.values() if not p["selector_eligible"]
        ],
        "limitations": [
            "Full norm means stored parser output; this does not certify source extraction or legal completeness",
            "Unbound originals and table rows are preserved and bypass relevance filtering",
            "Oversized norms are not split or clipped; they bypass filtering and may exceed the generation budget",
            "No Jev scores or answer quality measured by this audit",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument("--source-docs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sidecar = ParentSidecar.model_validate_json(args.sidecar.read_bytes())
    if sidecar.version != 3 or sidecar.snapshot_sha256 != snapshot_hash(args.snapshot):
        raise ValueError("Audit requires a v3 sidecar bound to the supplied snapshot")
    titles, missing = source_titles(sidecar, args.source_docs)
    result = audit(snapshot_passages(args.snapshot), sidecar, titles)
    result["missing_titles"] = missing
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(
        args.out / "document-titles.json",
        {s: t.model_dump() for s, t in titles.items()},
    )
    write_json(args.out / "corpus-audit.json", result)
    print(
        json.dumps(
            {**result["summary"], "missing_titles": missing},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
