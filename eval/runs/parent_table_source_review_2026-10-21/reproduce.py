"""Reproduce the bounded PDF/IR inspection without parsing or model calls."""

# ANCHOR: immutable PDF + existing source-keyed IR review → page inventory and
# exact witnesses, including text/orig/list markers outside table cells. The
# inventory is diagnostic; it neither reconstructs rows nor permits selection.
from __future__ import annotations

import argparse
import hashlib
import json
import socket
from pathlib import Path

import pymupdf


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def normalize(text):
    return " ".join(text.split())


def on_page(item, page):
    return any(p.get("page_no") == page for p in item.get("prov", []))


def inspect(source, review_path, samples, witnesses, render_dir):
    review_bytes = review_path.read_bytes()
    review = json.loads(review_bytes)
    source_bytes = source.read_bytes()
    ir_path = Path(review["ir_path"])
    ir_bytes = ir_path.read_bytes()
    if digest(source_bytes) != review["source_sha256"]:
        raise ValueError(f"Source changed: {source}")
    if digest(ir_bytes) != review["ir_sha256"]:
        raise ValueError(f"IR changed: {ir_path}")
    ir = json.loads(ir_bytes)
    inventory, excerpts, checks = [], [], []
    with pymupdf.open(stream=source_bytes, filetype="pdf") as pdf:
        for page_no, page in enumerate(pdf, 1):
            text = page.get_text(sort=True)
            tables = [t for t in ir["tables"] if on_page(t, page_no)]
            texts = [t for t in ir["texts"] if on_page(t, page_no)]
            table_text = "\n".join(
                c["text"] for t in tables for c in t["data"]["table_cells"]
            )
            plain_text = "\n".join(t["text"] for t in texts)
            original_text = "\n".join(t.get("orig", t["text"]) for t in texts)
            with_markers = "\n".join(
                f"{t.get('marker', '')} {t['text']}" for t in texts
            )
            inventory.append(
                {
                    "page": page_no,
                    "pdf_text_chars": len(text),
                    "table_refs": [t["self_ref"] for t in tables],
                    "table_columns": [t["data"]["num_cols"] for t in tables],
                    "nonempty_table_cells": sum(
                        bool(c["text"].strip())
                        for t in tables
                        for c in t["data"]["table_cells"]
                    ),
                    "text_refs": [t["self_ref"] for t in texts],
                    "list_markers": {
                        t["self_ref"]: t["marker"] for t in texts if t.get("marker")
                    },
                }
            )
            for witness_page, witness in witnesses:
                if witness_page != page_no:
                    continue
                result = {
                    "page": page_no,
                    "witness": witness,
                    "in_pdf_text": witness in normalize(text),
                    "in_table_cells": witness in normalize(table_text),
                    "in_ir_text": witness in normalize(plain_text),
                    "in_ir_orig": witness in normalize(original_text),
                    "in_ir_marker_and_text": witness in normalize(with_markers),
                }
                if not result["in_pdf_text"] or not (
                    result["in_ir_orig"] or result["in_ir_marker_and_text"]
                ):
                    raise ValueError(f"Inspection witness no longer holds: {result}")
                checks.append(result)
            if page_no in samples:
                excerpts.append(
                    {
                        "page": page_no,
                        "pdf_text": text,
                        "ir_text_items": texts,
                        "table_review": [
                            t for t in review["tables"] if page_no in t["pages"]
                        ],
                    }
                )
                if render_dir:
                    render_dir.mkdir(parents=True, exist_ok=True)
                    page.get_pixmap(matrix=pymupdf.Matrix(1.2, 1.2)).save(
                        render_dir / f"{source.stem}-{page_no}.png"
                    )
    if source.read_bytes() != source_bytes or ir_path.read_bytes() != ir_bytes:
        raise ValueError("PDF or IR changed during inspection")
    if review_path.read_bytes() != review_bytes:
        raise ValueError("Previous review changed during inspection")
    return {
        "source": source.name,
        "source_sha256": digest(source_bytes),
        "ir_sha256": digest(ir_bytes),
        "previous_review_sha256": digest(review_bytes),
        "pages": inventory,
        "sample_pages": samples,
        "witnesses": checks,
        "excerpts": excerpts,
        "row_replacement_ready": False,
        "original_protection_retained": True,
    }


def inspect_saved_dependencies(run):
    manifest_bytes = (run / "manifest.json").read_bytes()
    report_bytes = (run / "report-0.35-references.json").read_bytes()
    case = json.loads(manifest_bytes)["cases"]["G009"]
    report = next(
        c for c in json.loads(report_bytes)["cases"] if c["case_id"] == "G009"
    )
    selected = report["reference_contexts"]["jev"]["passages"]
    combined = normalize("\n".join(p["text"] for p in selected))
    norms = []
    for index, candidate in enumerate(case["candidates"], 1):
        metadata = candidate["metadata"]
        if metadata.get("source") != "2464.md" or metadata.get("clause") not in {
            "46",
            "47",
            "49",
            "100",
        }:
            continue
        norms.append(
            {
                "candidate_id": index,
                "clause": metadata["clause"],
                "parent_id": metadata["parent_id"],
                "score": report["scores"].get(str(index)),
                "selected_canonical_unit": index in report["selected_ids"],
                "complete_saved_text_in_selected_context": (
                    normalize(candidate["text"]) in combined
                ),
                "candidate_text": candidate["text"],
            }
        )
    return {
        "case_id": "G009",
        "query": case["query"],
        "manifest_sha256": digest(manifest_bytes),
        "reference_report_sha256": digest(report_bytes),
        "norms": norms,
        "selected_passages": selected,
        "selected_context_contains_47_opening_sentence": (
            "общая продолжительность обучения требованиям охраны труда суммируется."
            in combined
        ),
        "selected_context_contains_40_hours_phrase": "40 часов" in combined,
        "selected_context_contains_microenterprise_stem": "микропредприят" in combined,
        "answer_quality_measured": False,
        "legal_applicability_adjudicated": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-docs", type=Path, required=True)
    parser.add_argument("--prior-review", type=Path, required=True)
    parser.add_argument("--jev-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--render-dir", type=Path)
    args = parser.parse_args()

    def offline(*args, **kwargs):
        raise RuntimeError("Network disabled during PDF/IR inspection")

    socket.socket = offline
    socket.create_connection = offline
    configurations = [
        (
            "29н.pdf",
            [18, 19, 35, 36, 45, 46, 50, 55, 56, 69],
            [(50, "Велоэргометрия"), (55, "<1> Условные обозначения:")],
        ),
        (
            "776н.pdf",
            [15, 17, 49, 63, 80, 106, 107, 108, 112],
            [(107, "2.19."), (108, "2.38."), (112, "8.6."), (112, "9.5.")],
        ),
    ]
    documents = [
        inspect(
            args.source_docs / name,
            args.prior_review / (name + ".tables.json"),
            samples,
            witnesses,
            args.render_dir,
        )
        for name, samples, witnesses in configurations
    ]
    result = {
        "version": "bounded-table-source-inspection-v1",
        "extractor": "PyMuPDF",
        "extractor_version": pymupdf.VersionBind,
        "implementation_sha256": digest(Path(__file__).read_bytes()),
        "scope": "Page inventory + six exact witnesses + 19 manually viewed pages",
        "limitations": [
            "Witnesses do not prove full PDF/OCR coverage or semantic row binding.",
            "Raw text order, markers, header flags and column counts need review.",
            "No legal currency check or complete table reconstruction is performed.",
        ],
        "documents": documents,
        "saved_dependency_inspection": inspect_saved_dependencies(args.jev_run),
        "paid_calls": 0,
        "row_replacement_ready": False,
    }
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out.exists() and args.out.read_text() != encoded:
        raise ValueError("Existing audit differs; choose a new --out")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(encoded)
    print(
        json.dumps(
            {
                "documents": len(documents),
                "pages_in_inventory": sum(len(d["pages"]) for d in documents),
                "sample_pages": sum(len(d["sample_pages"]) for d in documents),
                "witnesses": sum(len(d["witnesses"]) for d in documents),
                "row_replacement_ready": False,
            }
        )
    )


if __name__ == "__main__":
    main()
