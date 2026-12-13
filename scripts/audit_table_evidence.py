"""Review source-keyed cached tables without parsing, embeddings or paid calls."""

from __future__ import annotations

# ANCHOR: explicit source files + existing parser cache → separate cell/row audit.
# Immutable source/IR hashes, exact cell text/order, no lifting original protection.
import argparse
import json
import socket
from collections import Counter
from pathlib import Path

from src.indexing.file_handler import PARSER_VERSION
from src.indexing.table_evidence import review_cached_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-docs", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def offline(*args, **kwargs):
        raise RuntimeError("Network disabled during cached table review")

    socket.socket = offline
    socket.create_connection = offline
    if len(set(args.sources)) != len(args.sources) or any(
        Path(s).name != s for s in args.sources
    ):
        raise ValueError("Unique source basenames are required")
    reviews = [
        review_cached_tables(
            args.source_docs / s, args.cache_dir, parser_schema=PARSER_VERSION
        )
        for s in args.sources
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for review in reviews:
        path = args.out / (review.source + ".tables.json")
        content = review.model_dump(mode="json")
        if path.exists() and json.loads(path.read_text()) != content:
            raise ValueError("Existing table review differs; choose another --out")
        path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n")
        summary = {
            "source": review.source,
            "source_sha256": review.source_sha256,
            "ir_sha256": review.ir_sha256,
            "tables": len(review.tables),
            "cells": review.cell_count,
            "rows": sum(len(t.rows) for t in review.tables),
            "cell_text_preserved": review.cell_text_preserved,
            "tables_without_findings": sum(not t.issues for t in review.tables),
            "header_origins": dict(Counter(t.header_origin for t in review.tables)),
            "findings": dict(Counter(i for t in review.tables for i in t.issues)),
            "largest_row_chars": max(
                (len(r.text) for t in review.tables for r in t.rows), default=0
            ),
            "original_protection_retained": review.original_protection_retained,
        }
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    (args.out / "summary.json").write_text(
        json.dumps(
            {
                "documents": summaries,
                "paid_calls": 0,
                "source_documents_changed": False,
                "original_protection_retained": True,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
