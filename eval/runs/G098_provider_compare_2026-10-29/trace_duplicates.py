"""Replay duplicate provenance from recorded passages and read-only SQLite."""

# ANCHOR: saved retrieval -> local expansion -> merge -> parent replacement.
# BM25 re-search is explicitly disabled to isolate the bbox mechanism; this is
# not a rerun of the complete historical graph. No network or model calls.

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from src.indexing.parent_context import ParentSidecar, ParentStats, replace_from_sidecar
from src.v7.context_format import format_generation_context
from src.v7.cross_ref import expand_cross_references
from src.v7.hard_gates import sanitize_for_llm
from src.v7.pack_context import _merge_new_at_tail

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "eval/runs/generation_cap_probe2_2026-10-22"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--expect-fixed", action="store_true")
args = parser.parse_args()
manifest = json.loads((SOURCE / "manifest.json").read_text())
snapshot = (ROOT / manifest["index_path"]).resolve()
saved = next(
    row
    for row in map(json.loads, (SOURCE / "outputs.jsonl").read_text().splitlines())
    if row["case_id"] == "G098"
)
assert hashlib.sha256(saved["outputs"]["context"].encode()).hexdigest() == (
    "d796fcd8af5267d6368d97ff7cd15eb0dbe13aff5cb06f7e715e11250f13430d"
)
passages = saved["outputs"]["retrieval_attempts"][0]["passages"]
with sqlite3.connect(
    (snapshot / "chroma.sqlite3").as_uri() + "?mode=ro", uri=True
) as db:
    records = defaultdict(dict)
    for ident, key, string, integer, floating, boolean in db.execute(
        "SELECT id,key,string_value,int_value,float_value,bool_value "
        "FROM embedding_metadata ORDER BY id"
    ):
        records[ident][key] = next(
            (v for v in (string, integer, floating, boolean) if v is not None), None
        )
documents = []
for record in records.values():
    text = record.pop("chroma:document", "")
    documents.append(SimpleNamespace(page_content=text, metadata=record))


class ReadOnlyBackend:
    def get_by_filter(self, where, limit):
        return [
            doc
            for doc in documents
            if all(doc.metadata.get(k) == v for k, v in where.items())
        ][:limit]


def target_counts(items):
    return dict(
        Counter(
            str(p.get("chunk_id", p.get("metadata", {}).get("chunk_id")))
            for p in items
            if p.get("metadata", {}).get("source") == "29н.pdf"
            and p.get("chunk_id", p.get("metadata", {}).get("chunk_id")) in (93, 97)
            and not p.get("metadata", {}).get("parent_id")
        )
    )


expanded = expand_cross_references(
    passages, ReadOnlyBackend(), query="", bm25_fn=lambda *args, **kwargs: []
)
merged = _merge_new_at_tail(passages, expanded)
sidecar = ParentSidecar.model_validate_json(
    (snapshot / "parent_context.json").read_bytes()
)
stats = ParentStats()
parents = replace_from_sidecar(merged, sidecar, 3000, stats=stats, mode="all")
stages = {
    "retrieved": target_counts(passages),
    "expanded_without_bm25_research": target_counts(expanded),
    "merged": target_counts(merged),
    "after_parents": target_counts(parents),
}
assert stages["retrieved"] == {}
for stage in list(stages)[1:]:
    expected = 1 if args.expect_fixed else 3
    assert stages[stage] == {"93": expected, "97": expected}, (stage, stages[stage])

anchors = [
    p["chunk_id"]
    for p in passages
    if p["metadata"].get("source") == "29н.pdf"
    and p["metadata"].get("page_no") == 9
    and p["metadata"].get("bbox")
    == next(
        d.metadata["bbox"]
        for d in documents
        if d.metadata.get("source") == "29н.pdf" and d.metadata.get("chunk_id") == 93
    )
]
assert anchors == [95, 96, 94]
parent_entries = {
    str(cid): {
        "parent_id": sidecar.entries["29н.pdf"][str(cid)].parent_id,
        "preserves_child": sidecar.entries["29н.pdf"][str(cid)].rule.preserves_child,
    }
    for cid in (93, 97)
}
candidate = format_generation_context(
    [{**p, "text": sanitize_for_llm(p["text"])} for p in parents][:30]
)
report = {
    "expect_fixed": args.expect_fixed,
    "source_run": str(SOURCE.relative_to(ROOT)),
    "source_context_sha256": hashlib.sha256(
        saved["outputs"]["context"].encode()
    ).hexdigest(),
    "saved_source_parent_deduplicated": saved["outputs"]["parent_deduplicated"],
    "bbox_anchor_chunks": anchors,
    "duplicate_original_chunks": [93, 97],
    "stages": stages,
    "parent_entries": parent_entries,
    "isolated_replay_matches_entire_saved_context": candidate
    == saved["outputs"]["context"],
    "limitation": "BM25 re-search disabled; no complete historical graph replay is claimed",
}
(
    OUT
    / (
        "duplicate-lineage-fixed.json"
        if args.expect_fixed
        else "duplicate-lineage.json"
    )
).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=2))
