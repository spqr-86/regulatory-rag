"""Rebuild evidence preparation against a frozen corpus without embeddings or LLMs."""

from __future__ import annotations

# ANCHOR: read-only snapshot + prior source-bound sidecar → new external artifacts.
# Compare all source text modulo whitespace, validate every partition, retain old runs.
import argparse
import hashlib
import json
import socket
from pathlib import Path

from scripts.build_parent_sidecar import build_sidecar, save_sidecar
from src.indexing.evidence_structure import (
    build_document_structure,
    write_structure_bundle,
)
from src.indexing.parent_context import ParentSidecar, snapshot_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--sidecar-reference", type=Path, required=True)
    parser.add_argument("--source-docs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def offline(*args, **kwargs):
        raise RuntimeError("Network disabled during structural evidence verification")

    socket.socket = offline
    socket.create_connection = offline
    old = ParentSidecar.model_validate_json(args.sidecar_reference.read_bytes())
    if old.snapshot_sha256 != snapshot_hash(args.snapshot):
        raise ValueError("Reference belongs to another snapshot")
    documents = []
    for source, digest in old.source_sha256.items():
        if Path(source).name != source:
            raise ValueError("Source must be a basename")
        document = build_document_structure(args.source_docs / source)
        if document.source_sha256 != digest:
            raise ValueError(f"Source changed: {source}")
        before = " ".join("\n".join(n.text for n in old.norms[source].values()).split())
        after = " ".join("\n".join(n.text for n in document.norms).split())
        if before != after:
            raise ValueError(f"Reconstruction changed source content: {source}")
        documents.append(document)
        print(
            json.dumps(
                {"source": source, "status": document.status, "issues": document.issues}
            ),
            flush=True,
        )
    sidecar = build_sidecar(args.snapshot, args.source_docs, structures=documents)
    args.out.mkdir(parents=True, exist_ok=True)
    save_sidecar(sidecar, args.out / "parent_context.json")
    summary = write_structure_bundle(
        documents, args.out, snapshot_sha256=sidecar.snapshot_sha256
    )
    old_large = [
        {"source": source, "parent_id": pid, "chars": len(n.text)}
        for source, norms in old.norms.items()
        for pid, n in norms.items()
        if len(n.text) > 12000
    ]
    new_large = [
        {
            "source": d.source,
            "parent_id": n.parent_id,
            "chars": len(n.text),
            "part_count": len(n.parts),
            "largest_part": max(p.end - p.start + len(p.context) for p in n.parts),
            "oversized_parts": sum(p.oversized for p in n.parts),
        }
        for d in documents
        for n in d.norms
        if len(n.text) > 12000
    ]
    audit = {
        "summary": summary,
        "snapshot_sha256": sidecar.snapshot_sha256,
        "sidecar_sha256": hashlib.sha256(
            (args.out / "parent_context.json").read_bytes()
        ).hexdigest(),
        "source_content_preserved": len(documents),
        "partitions_validated": sum(len(d.norms) for d in documents),
        "norms_with_preparation_findings": sum(
            len(v) for v in sidecar.norm_structure_issues.values()
        ),
        "parts": sum(len(n.parts) for d in documents for n in d.norms),
        "old_large_norms": old_large,
        "new_large_norms": new_large,
        "oversized_parts": [
            {
                "source": d.source,
                "parent_id": n.parent_id,
                "start": p.start,
                "end": p.end,
            }
            for d in documents
            for n in d.norms
            for p in n.parts
            if p.oversized
        ],
        "paid_calls": 0,
    }
    (args.out / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                **summary,
                "old_large_norms": len(old_large),
                "new_large_norms": len(new_large),
                "oversized_parts": len(audit["oversized_parts"]),
                "paid_calls": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
