"""Analysis denominators include unchanged children and absorbed parent candidates."""

import json
import sqlite3

import pytest

from scripts.analyze_parent_rule import (
    PassageDecision,
    analyze_cases,
    diverse_examples,
    load_cases,
)
from src.indexing.parent_context import ParentEntry, ParentSidecar
from src.indexing.parent_rule import build_rule_features
from src.indexing.parents.norms import Norm


def test_analysis_counts_selection_before_dedup_and_keeps_missing_parent():
    norm = Norm(
        "law", "item", "1", ("1. Обязаны:", "а) руководители;", "б) работники."), 0
    )
    children = ["а) руководители;", norm.text, "Нет соответствия родителю."]
    passages = [
        {"chunk_id": i, "metadata": {"source": "law"}, "text": text}
        for i, text in enumerate(children, 1)
    ]
    sidecar = ParentSidecar(
        version=2,
        snapshot_sha256="hash",
        entries={
            "law": {
                str(i): ParentEntry(
                    parent_id=norm.id,
                    text=norm.text,
                    snapshot_sha256="hash",
                    rule=build_rule_features(p["metadata"], p["text"], norm, norm.text),
                )
                for i, p in enumerate(passages[:2], 1)
            }
        },
    )
    summary, decisions = analyze_cases([passages], sidecar)
    assert summary["input_passages"] == 3
    assert summary["all"]["selected"] == 2
    assert summary["all"]["deduplicated"] == 1
    assert summary["all"]["emitted_parents"] == 1
    assert summary["all"]["body_chars"] == len(norm.text) + len(children[-1])
    assert summary["rule"]["selected"] == 1
    assert summary["rule"]["children"] == 2
    assert summary["rule"]["body_chars"] == 2 * len(norm.text) + len(children[-1])
    assert len(decisions) == 3


def test_analysis_never_silently_drops_missing_labelled_chunks(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    with sqlite3.connect(snapshot / "chroma.sqlite3") as con:
        con.execute(
            "create table embedding_metadata (id integer, key text, string_value text, int_value integer)"
        )
        con.executemany(
            "insert into embedding_metadata values (1, ?, ?, null)",
            [
                ("source", "law"),
                ("chunk_id", "1"),
                ("chroma:document", "Ребёнок"),
            ],
        )
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        json.dumps({"question": "Q", "relevant_chunk_ids": ["law#1", "law#1"]})
    )
    cases = load_cases(snapshot, labels)
    assert len(cases) == 1 and len(cases[0]) == 1
    labels.write_text(json.dumps({"question": "Q", "relevant_chunk_ids": ["law#99"]}))
    with pytest.raises(ValueError, match="law#99"):
        load_cases(snapshot, labels)


def test_snapshot_metadata_roundtrip_preserves_rule_binding(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    with sqlite3.connect(snapshot / "chroma.sqlite3") as con:
        con.execute(
            "create table embedding_metadata (id integer, key text, string_value text, int_value integer)"
        )
        con.executemany(
            "insert into embedding_metadata values (1, ?, ?, ?)",
            [
                ("source", "law", None),
                ("chunk_id", None, 1),
                ("chroma:document", "Ребёнок", None),
                ("table_row_id", None, 2),
            ],
        )
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"question": "Q", "relevant_chunk_ids": ["law#1"]}))
    assert load_cases(snapshot, labels)[0][0]["metadata"]["table_row_id"] == 2


def test_example_selection_covers_reasons_before_repeating_sources():
    rows = [
        PassageDecision(f"source{i}", "1", "child", None, False, "child_not_preserved")
        for i in range(20)
    ]
    rows.append(
        PassageDecision(
            "law", "2", "complete provision", None, False, "no_fragment_evidence"
        )
    )
    assert {d.reason for d in diverse_examples(rows, False)} == {
        "child_not_preserved",
        "no_fragment_evidence",
    }
