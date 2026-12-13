"""Offline contract tests for parent replacement before context validation."""

# ANCHOR: snapshot-bound replacement, window deduplication and packing budgets;
# recorded article 14 windows reproduce loss of the dangerous-conditions class.

import copy
import json
import os
import sqlite3
from pathlib import Path

import pytest

from src.v7 import pack_context as pack
from src.v7.config import V7Config, v7_config


@pytest.fixture
def sidecar(tmp_path, monkeypatch):
    from src.indexing import parent_context as parents

    with sqlite3.connect(tmp_path / "chroma.sqlite3") as con:
        con.execute(
            "create table embedding_metadata (id integer, key text, string_value text, int_value integer)"
        )
        con.executemany(
            "insert into embedding_metadata values (1, ?, ?, null)",
            [("source", "law"), ("chunk_id", "1"), ("chroma:document", "Child text")],
        )
    monkeypatch.setattr(parents, "active_snapshot", lambda: tmp_path)
    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_ENABLE", True)
    parents._load_sidecar.cache_clear()

    def write(rows=None, **overrides):
        digest = parents.snapshot_hash(tmp_path)
        data = {
            "version": 2,
            "snapshot_sha256": digest,
            "entries": {
                "law": {
                    str(cid): {
                        "parent_id": pid,
                        "text": text,
                        "snapshot_sha256": digest,
                    }
                    for cid, pid, text in (rows or [(1, "p1", "Parent text")])
                }
            },
        }
        data.update(overrides)
        (tmp_path / "parent_context.json").write_text(json.dumps(data))

    return tmp_path, write


def passage(cid=1, source="law"):
    return {
        "chunk_id": cid,
        "score": 0.7,
        "text": "Child text",
        "metadata": {"source": source, "chunk_id": cid, "page": 7, "title": "Title"},
    }


def packed(passages, **kwargs):
    return pack.pack_context(passages, "query", {}, crossref_expander=None, **kwargs)


def test_replace_preserves_provenance_and_input(sidecar):
    _, write = sidecar
    write()
    original = [passage()]
    before = copy.deepcopy(original)
    result = packed(original)["final_context"][0]
    assert result["text"] == "Parent text"
    assert result["chunk_id"] == 1 and result["score"] == 0.7
    assert result["metadata"] == {
        **before[0]["metadata"],
        "child_chunk_id": 1,
        "child_chunk_ids": [1],
        "parent_id": "p1",
        "child_score": 0.7,
    }
    assert original == before


def test_dedup_order_unknown_and_source_boundary(sidecar):
    _, write = sidecar
    write([(1, "p1", "First window"), (2, "p1", "First window"), (3, "p3", "Third")])
    rows = [passage(3), passage(1), passage(99), passage(2), passage(1, "other")]
    result = packed(rows)["final_context"]
    assert [p["text"] for p in result] == [
        "Third",
        "First window",
        "Child text",
        "Child text",
    ]
    assert result[2:] == rows[2:3] + rows[4:]


@pytest.mark.parametrize("order", [(153, 169), (169, 153)])
def test_distinct_article_windows_preserve_classification(sidecar, order):
    from eval.run_retrieval_eval import extract_chunk_ids

    _, write = sidecar
    recorded = json.loads(
        (Path(__file__).parent / "fixtures/parent_article14_windows.json").read_text()
    )
    entries = recorded["entries"]
    write([(int(cid), e["parent_id"], e["text"]) for cid, e in entries.items()])
    rows = [passage(cid) for cid in (*order, order[0])]
    before = copy.deepcopy(rows)
    result = packed(rows, limits=pack.PackLimits(3, 2000))
    context = result["final_context"]
    assert [p["text"] for p in context] == [entries[str(cid)]["text"] for cid in order]
    assert "Опасными условиями труда (4 класс)" in "\n".join(p["text"] for p in context)
    assert extract_chunk_ids(context) == [f"law#{cid}" for cid in order]
    assert result["parent_context"]["replaced"] == 2
    assert result["parent_context"]["deduplicated"] == 1
    assert result["dropped"] == 0
    assert rows == before


def test_distinct_windows_still_respect_pack_budget(sidecar):
    _, write = sidecar
    write([(1, "same", "First window"), (2, "same", "Different window")])
    rows = [passage(1), passage(2)]
    budget = pack.passage_cost({**rows[0], "text": "First window"})
    result = packed(rows, limits=pack.PackLimits(3, budget))
    assert [p["text"] for p in result["final_context"]] == ["First window"]
    assert result["parent_context"]["replaced"] == 2
    assert result["parent_context"]["deduplicated"] == 0
    assert result["dropped"] == 1


def test_disabled_is_byte_identical_and_lazy(sidecar, monkeypatch):
    from src.indexing import parent_context as parents

    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_ENABLE", False)
    monkeypatch.setattr(
        parents, "active_snapshot", lambda: pytest.fail("disabled must not load")
    )
    rows = [passage(), passage(2)]
    assert json.dumps(packed(rows), sort_keys=True) == json.dumps(
        {"final_context": rows, "status": "ok", "dropped": 0}, sort_keys=True
    )


@pytest.mark.parametrize(
    "failure", ["missing", "mismatch", "broken", "invalid_entry", "oversize"]
)
def test_sidecar_failure_is_warning_and_legacy_result(sidecar, caplog, failure):
    path, write = sidecar
    if failure == "mismatch":
        write(snapshot_sha256="wrong")
    elif failure == "broken":
        (path / "parent_context.json").write_text("{")
    elif failure == "invalid_entry":
        write(entries={"law": {"1": {"parent_id": "p1", "text": 42}}})
    elif failure == "oversize":
        write([(1, "p1", "x" * 3001)])
    rows = [passage()]
    assert packed(rows)["final_context"] == rows
    assert "parent" in caplog.text.lower()
    assert any(r.levelname == "WARNING" for r in caplog.records)


def test_cache_separates_flag_sidecar_and_snapshot(sidecar, monkeypatch):
    path, write = sidecar
    write()
    cache = {}
    rows = [passage()]
    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_ENABLE", False)
    old_key = pack.candidate_version(rows, {}, "query")
    assert packed(rows, cache=cache)["final_context"] == rows
    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_ENABLE", True)
    assert pack.candidate_version(rows, {}, "query") != old_key
    assert packed(rows, cache=cache)["final_context"][0]["text"] == "Parent text"
    write([(1, "p1", "Updated window")])
    assert packed(rows, cache=cache)["final_context"][0]["text"] == "Updated window"
    db = path / "chroma.sqlite3"
    stamp = db.stat().st_mtime_ns
    with sqlite3.connect(db) as con:
        con.execute(
            "update embedding_metadata set string_value='changed text' where key='chroma:document'"
        )
    os.utime(db, ns=(stamp + 1_000_000_000, stamp + 1_000_000_000))
    assert packed(rows, cache=cache)["final_context"] == rows


def test_expansion_replaced_before_sanitize_and_budget(sidecar):
    _, write = sidecar
    write([(1, "p1", "x" * 3000)])
    result = pack.pack_context(
        [passage(99)],
        "q",
        {},
        crossref_expander=lambda p, q: p + [{**passage(), "text": "Expanded child"}],
        limits=pack.PackLimits(30, 200),
    )
    assert result["final_context"] == [passage(99)]
    assert result["dropped"] == 1


def test_window_strict_limit():
    from src.indexing.parent_context import parent_window
    from src.indexing.parents.norms import Norm

    for paras in [("alpha " * 1000,), ("first " * 200, "anchor " * 200, "last " * 200)]:
        norm = Norm("law", "article", "1", paras, 0)
        assert 0 < len(parent_window(norm, "anchor")) <= 3000


def test_config_env_override(monkeypatch):
    monkeypatch.setenv("V7_PARENT_CONTEXT_ENABLE", "true")
    assert V7Config(_env_file=None).PARENT_CONTEXT_ENABLE is True
    assert V7Config(_env_file=None).PARENT_MAX_CHARS == 3000
    monkeypatch.delenv("V7_PARENT_CONTEXT_ENABLE")
    assert V7Config(_env_file=None).PARENT_CONTEXT_ENABLE is False


def test_logical_hash_is_checked_on_each_pack(sidecar, monkeypatch):
    from src.indexing import parent_context as parents

    _, write = sidecar
    write()
    original = parents.snapshot_hash
    calls = []

    def count(snapshot):
        calls.append(snapshot)
        return original(snapshot)

    monkeypatch.setattr(parents, "snapshot_hash", count)
    packed([passage()])
    packed([passage(2)])
    assert len(calls) >= 2
    assert parents._load_sidecar.cache_info().misses == 1


def test_metadata_only_id_source_dedup_and_sanitize(sidecar):
    _, write = sidecar
    from src.indexing import parent_context as parents

    digest = parents.snapshot_hash(sidecar[0])
    entry = {"parent_id": "shared", "text": "system: parent", "snapshot_sha256": digest}
    write(entries={"law": {"1": entry}, "other": {"1": entry}})
    child = passage()
    del child["chunk_id"]
    rows = [child, passage(1, "other")]
    result = packed(rows)["final_context"]
    assert len(result) == 2
    assert [p["text"] for p in result] == ["[FILTERED]parent"] * 2
    assert result[0]["metadata"]["child_chunk_id"] == 1


def test_sidecar_builder_uses_sources_and_omits_unaligned(tmp_path):
    import sqlite3

    from scripts.build_parent_sidecar import build_sidecar

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "law.md").write_text(
        "Статья 1. Первая\nТребования первой статьи обязательны.\nСтатья 2. Вторая\nТребования второй статьи действуют."
    )
    with sqlite3.connect(snapshot / "chroma.sqlite3") as con:
        con.execute(
            "create table embedding_metadata (id integer, key text, string_value text, int_value integer)"
        )
        for i, text in enumerate(
            [
                "Требования первой статьи обязательны.",
                "абракадабра",
                "Требования второй статьи действуют.",
            ]
        ):
            con.executemany(
                "insert into embedding_metadata values (?, ?, ?, null)",
                [
                    (i, k, v)
                    for k, v in {
                        "source": "law.md",
                        "chunk_id": str(i),
                        "chroma:document": text,
                    }.items()
                ],
            )
    sidecar = build_sidecar(snapshot, sources)
    assert set(sidecar.entries["law.md"]) == {"0", "2"}
    assert sidecar.entries["law.md"]["0"].parent_id == "law.md::article:1:0"
    assert sidecar.entries["law.md"]["2"].parent_id == "law.md::article:2:1"
    assert sidecar.entries["law.md"]["0"].rule is not None

    # CLI output override must leave the snapshot itself untouched.
    import subprocess
    import sys

    destination = tmp_path / "external" / "parent_context.json"
    before = {p.name: p.read_bytes() for p in snapshot.iterdir()}
    subprocess.run(
        [
            sys.executable,
            "scripts/build_parent_sidecar.py",
            "--snapshot",
            str(snapshot),
            "--source-docs",
            str(sources),
            "--output",
            str(destination),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (
        json.loads(destination.read_text())["snapshot_sha256"]
        == sidecar.snapshot_sha256
    )
    assert {p.name: p.read_bytes() for p in snapshot.iterdir()} == before


def test_logical_hash_and_key_ignore_physical_changes(sidecar):
    from src.indexing import parent_context as parents

    path, write = sidecar
    write()
    digest = parents.snapshot_hash(path)
    key = pack.candidate_version([passage()], {}, "query")
    with sqlite3.connect(path / "chroma.sqlite3") as con:
        con.execute("pragma journal_mode=wal")
        con.execute("create table unrelated (value text)")
        con.execute("insert into unrelated values ('client bookkeeping')")
        con.commit()
        con.execute("pragma wal_checkpoint(truncate)")
        con.execute("vacuum")
    assert parents.snapshot_hash(path) == digest
    assert pack.candidate_version([passage()], {}, "query") == key
    assert packed([passage()])["final_context"][0]["metadata"]["parent_id"] == "p1"
    with sqlite3.connect(path / "chroma.sqlite3") as con:
        con.execute("insert into embedding_metadata values (2, 'chunk_id', '2', null)")
    assert parents.snapshot_hash(path) != digest
    with sqlite3.connect(path / "chroma.sqlite3") as con:
        con.execute("delete from embedding_metadata where id=2")
    assert parents.snapshot_hash(path) == digest


@pytest.mark.parametrize(
    "override, reason",
    [
        ({"version": 1}, "пересобрать sidecar"),
        ({"snapshot_sha256": "foreign"}, "fingerprint mismatch"),
    ],
)
def test_failure_reason_in_pack_debug(sidecar, caplog, override, reason):
    _, write = sidecar
    write(**override)
    result = packed([passage()])
    assert result["final_context"] == [passage()]
    stats = result["parent_context"]
    assert stats["replaced"] == 0 and stats["children"] == 1
    assert reason in stats["unavailable_reason"]
    assert reason in caplog.text


def test_pack_parent_counters(sidecar):
    _, write = sidecar
    write([(1, "same", "Parent"), (2, "same", "Parent")])
    result = packed([passage(1), passage(2), passage(99)])
    assert result["parent_context"] == {
        "replaced": 1,
        "children": 1,
        "deduplicated": 1,
        "truncated": 0,
        "slots_lost": v7_config.MAX_CHUNKS_FOR_LLM - 2,
        "unavailable_reason": None,
    }


@pytest.mark.integration
def test_hash_survives_chroma_open_on_snapshot_copy(tmp_path, monkeypatch):
    """Use only a disposable copy; explicit vectors prevent embedding downloads/calls."""
    import shutil
    import socket
    from pathlib import Path

    import chromadb
    from chromadb.config import Settings

    from src.indexing import parent_context as parents

    original = Path("chroma_db.snapshots/build-8cs1plb3")
    if not original.is_dir():
        pytest.skip("local snapshot is unavailable")
    snapshot = tmp_path / "snapshot"
    shutil.copytree(original, snapshot)
    monkeypatch.setattr(parents, "active_snapshot", lambda: snapshot)

    def offline(*args, **kwargs):
        raise AssertionError("network forbidden")

    monkeypatch.setattr(socket, "create_connection", offline)
    digest = parents.snapshot_hash(snapshot)
    key = parents.parent_cache_version(3000)
    client = chromadb.PersistentClient(
        str(snapshot), settings=Settings(anonymized_telemetry=False)
    )
    assert parents.snapshot_hash(snapshot) == digest
    assert parents.parent_cache_version(3000) == key
    collection = client.create_collection(
        "parent-binding-test", embedding_function=None
    )
    collection.add(
        ids=["test"],
        documents=["test text"],
        metadatas=[{"source": "test", "chunk_id": 1}],
        embeddings=[[1.0, 0.0, 0.0]],
    )
    assert parents.snapshot_hash(snapshot) != digest
    collection.delete(ids=["test"])
    assert parents.snapshot_hash(snapshot) == digest
    loaded = parents._load_sidecar(parents._identity())
    assert loaded.sidecar is not None, loaded.reason
    source, entries = next(iter(loaded.sidecar.entries.items()))
    cid = next(iter(entries))
    result = parents.replace_parents([passage(int(cid), source)])
    assert result[0]["metadata"]["parent_id"]


@pytest.mark.parametrize("branch", ["simple", "complex"])
def test_node_debug_reaches_compiled_graph_eval(sidecar, branch):
    from langgraph.graph import END, START, StateGraph

    from eval.run_v7_eval import record_fields, run_query, summarize_parents
    from src.v7.nodes.evaluate_complex import evaluate_complex
    from src.v7.nodes.evaluate_triage import evaluate_triage
    from src.v7.state_types import RAGState

    _, write = sidecar
    write()
    plan = {
        "threshold": 0.1,
        "min_passages": 1,
        "min_keyword_overlap": 0.0,
        "max_single_doc_ratio": 1.0,
    }

    def prepare(state):
        return {
            "plan": plan,
            "retrieval_attempts": [
                {"stage": branch, "passages": [passage()], "attempt_plan": plan}
            ],
        }

    builder = StateGraph(RAGState)
    builder.add_node("prepare", prepare)
    builder.add_node(
        "evaluate", evaluate_triage if branch == "simple" else evaluate_complex
    )
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "evaluate")
    builder.add_edge("evaluate", END)
    row = record_fields(run_query(builder.compile(), "Parent text"))
    assert row["parent_context_stats"][0]["replaced"] == 1
    assert summarize_parents([row])["parent_replaced_total"] >= 1


def test_absorbed_child_ids_survive_parent_dedup(sidecar):
    from eval.run_retrieval_eval import extract_chunk_ids

    _, write = sidecar
    write([(1, "same", "Parent"), (2, "same", "Parent"), (3, "same", "Parent")])
    rows = [passage(1), passage(2), passage(3), passage(2), passage(1, "other")]
    before = copy.deepcopy(rows)
    context = packed(rows)["final_context"]
    assert len(context) == 2
    assert context[0]["metadata"]["child_chunk_ids"] == [1, 2, 3]
    assert extract_chunk_ids(context) == ["law#1", "law#2", "law#3", "other#1"]
    assert rows == before


def test_off_child_ids_keep_order_and_dedup(sidecar, monkeypatch):
    from eval.run_retrieval_eval import extract_chunk_ids

    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_ENABLE", False)
    rows = [passage(3), passage(1), passage(3), passage(1, "other")]
    context = packed(rows)["final_context"]
    assert context == rows
    assert extract_chunk_ids(context) == ["law#3", "law#1", "other#1"]


@pytest.mark.parametrize(
    "size,cap,expected", [(10, 5, 1), (10, 10, 0), (3000, 3000, 0)]
)
def test_parent_truncated_counts_actual_slicing_once(
    sidecar, monkeypatch, size, cap, expected
):
    _, write = sidecar
    write([(1, "same", "X" * size), (2, "same", "X" * size)])
    monkeypatch.setattr(v7_config, "PARENT_MAX_CHARS", cap)
    result = packed([passage(1), passage(2)])
    assert result["parent_context"]["truncated"] == expected
    assert len(result["final_context"][0]["text"]) == min(size, cap)


def test_parent_sidecar_records_prior_window_truncation(sidecar):
    from src.indexing import parent_context as parents

    path, write = sidecar
    write(
        entries={
            "law": {
                "1": {
                    "parent_id": "same",
                    "text": "Short window",
                    "snapshot_sha256": parents.snapshot_hash(path),
                    "truncated": True,
                }
            }
        }
    )
    assert packed([passage()])["parent_context"]["truncated"] == 1


@pytest.mark.parametrize("budget,expected", [(1000, 1), (51, 2)])
def test_parent_slots_lost_after_dedup_and_budget(sidecar, budget, expected):
    _, write = sidecar
    write([(1, "same", "Parent"), (2, "same", "Parent")])
    cache = {}
    rows = [passage(1), passage(2), passage(99)]
    limits = pack.PackLimits(max_passages=3, token_budget=budget)
    first = packed(rows, limits=limits, cache=cache)
    assert first["parent_context"]["slots_lost"] == expected
    assert packed(rows, limits=limits, cache=cache) == first
    first["parent_context"]["slots_lost"] = 999
    assert (
        packed(rows, limits=limits, cache=cache)["parent_context"]["slots_lost"]
        == expected
    )


def test_sidecar_builder_marks_capped_norm(tmp_path):
    from scripts.build_parent_sidecar import build_sidecar

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    sources = tmp_path / "sources"
    sources.mkdir()
    text = "Требования охраны труда обязательны. " * 120
    (sources / "law.md").write_text("Статья 1. Требования\n" + text)
    with sqlite3.connect(snapshot / "chroma.sqlite3") as con:
        con.execute(
            "create table embedding_metadata (id integer, key text, string_value text, int_value integer)"
        )
        con.executemany(
            "insert into embedding_metadata values (1, ?, ?, null)",
            [("source", "law.md"), ("chunk_id", "1"), ("chroma:document", text[:500])],
        )
    entry = build_sidecar(snapshot, sources).entries["law.md"]["1"]
    assert len(entry.text) <= 3000
    assert entry.truncated is True


@pytest.fixture
def rule_sidecar(sidecar, monkeypatch):
    from src.indexing import parent_context as parents
    from src.indexing.parent_rule import build_rule_features
    from src.indexing.parents.norms import Norm

    path, write = sidecar
    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_MODE", "rule")

    def prepare(child, paragraphs, meta=None, window=None):
        row = {**passage(), "text": child}
        row["metadata"].update(meta or {})
        norm = Norm("law", "item", "1", tuple(paragraphs), 0)
        text = window or norm.text
        features = build_rule_features(row["metadata"], child, norm, text)
        write(
            entries={
                "law": {
                    "1": {
                        "parent_id": norm.id,
                        "text": text,
                        "snapshot_sha256": parents.snapshot_hash(path),
                        "rule": features.model_dump(),
                    }
                }
            }
        )
        return row

    return prepare


@pytest.mark.parametrize("case", ["list", "complete", "table", "boundary"])
def test_rule_packing_decides_from_structural_evidence(rule_sidecar, case):
    intro = "1. Обучение проходят следующие работники:"
    items = ["а) руководители организации;", "б) специалисты по охране труда."]
    if case == "list":
        child, paragraphs, meta = items[0], [intro, *items], {"element_type": "text"}
    elif case == "boundary":
        child, paragraphs, meta = intro, [intro, *items], {}
    elif case == "table":
        paragraphs = [
            "| Работники | Срок |",
            "| --- | --- |",
            "| Руководители | 3 года |",
        ]
        child, meta = paragraphs[-1], {"element_type": "table", "table_row_id": 1}
    else:
        child = "1. Повторный инструктаж проводится каждые шесть месяцев."
        paragraphs, meta = [child, "Примечание: утверждено работодателем."], {
            "element_type": "list_item"
        }
    row = rule_sidecar(child, paragraphs, meta)
    before = copy.deepcopy(row)
    result = packed([row])
    expected = int(case != "complete")
    assert result["parent_context"]["replaced"] == expected
    assert result["parent_context"]["children"] == 1 - expected
    assert result["final_context"][0]["text"] == (
        "\n".join(paragraphs) if expected else child
    )
    assert row == before


def test_rule_legacy_sidecar_keeps_child(sidecar, monkeypatch):
    _, write = sidecar
    write()
    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_MODE", "rule")
    assert packed([passage()])["final_context"] == [passage()]


@pytest.mark.parametrize("change", ["text", "metadata", "cap"])
def test_rule_stale_evidence_or_clipped_intro_keeps_child(
    rule_sidecar, monkeypatch, change
):
    intro = "1. Обучение проходят следующие работники:"
    item = "а) руководители организации;"
    row = rule_sidecar(item, [intro, item])
    if change == "text":
        row["text"] += " Дополнительное доказательство."
    elif change == "metadata":
        row["metadata"]["part"] = "99"
    else:
        monkeypatch.setattr(v7_config, "PARENT_MAX_CHARS", 20)
    assert packed([row])["final_context"] == [row]


def test_rule_cache_separates_modes_but_off_ignores_mode(sidecar, monkeypatch):
    _, write = sidecar
    write()
    rows, cache = [passage()], {}
    all_key = pack.candidate_version(rows, {}, "query")
    assert packed(rows, cache=cache)["parent_context"]["replaced"] == 1
    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_MODE", "rule")
    assert pack.candidate_version(rows, {}, "query") != all_key
    assert packed(rows, cache=cache)["parent_context"]["replaced"] == 0
    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_ENABLE", False)
    off_key = pack.candidate_version(rows, {}, "query")
    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_MODE", "all")
    assert pack.candidate_version(rows, {}, "query") == off_key


def test_external_sidecar_loaded_without_snapshot_write(sidecar, monkeypatch, tmp_path):
    path, write = sidecar
    write()
    external = tmp_path / "external.json"
    (path / "parent_context.json").rename(external)
    monkeypatch.setattr(v7_config, "PARENT_SIDECAR_PATH", str(external))
    assert packed([passage()])["final_context"][0]["text"] == "Parent text"
    original_key = pack.candidate_version([passage()], {}, "query")
    external.write_text("{")
    assert pack.candidate_version([passage()], {}, "query") != original_key
    assert packed([passage()])["final_context"] == [passage()]


def test_rule_config_defaults_and_env_validation(monkeypatch):
    from pydantic import ValidationError

    assert V7Config(_env_file=None).PARENT_CONTEXT_MODE == "all"
    assert V7Config(_env_file=None).PARENT_SIDECAR_PATH == ""
    monkeypatch.setenv("V7_PARENT_CONTEXT_MODE", "rule")
    assert V7Config(_env_file=None).PARENT_CONTEXT_MODE == "rule"
    monkeypatch.setenv("V7_PARENT_CONTEXT_MODE", "guess")
    with pytest.raises(ValidationError):
        V7Config(_env_file=None)


def test_item_parent_puts_clause_number_into_fragment_header(sidecar):
    # G058: «13. Первичный инструктаж…» opened the fragment, the answer cited only
    # [Фрагмент 6]; the header is what the model copies into its citations.
    from src.v7.context_format import format_generation_context

    _, write = sidecar
    write([(1, "law::item:13:18", "13. Первичный инструктаж")])
    result = packed([passage()])["final_context"][0]
    assert result["metadata"]["clause"] == "13"
    assert "Пункт: 13; Реквизит: law п.13]" in format_generation_context([result])


@pytest.mark.parametrize(
    "parent_id", ["law::article:5:5", "law::preamble::0", "p1", "law::item::3"]
)
def test_non_item_parent_adds_no_clause(sidecar, parent_id):
    _, write = sidecar
    write([(1, parent_id, "Parent text")])
    result = packed([passage()])["final_context"][0]
    assert "clause" not in result["metadata"]


def test_window_from_inside_a_huge_item_adds_no_clause(sidecar):
    # 223н п. 10 swallows the classifier table: a window from its middle is not «п. 10».
    _, write = sidecar
    write(
        [(1, "law::item:10:274", "11.1 вследствие необеспеченности ими работодателем")]
    )
    result = packed([passage()])["final_context"][0]
    assert "clause" not in result["metadata"]


def test_rule_mode_expands_compact_parent_when_two_children_hit(sidecar, monkeypatch):
    """G156: two distinct chunks of compact п. 54 in rule mode merge into full parent."""
    from src.indexing import parent_context as parents
    from src.indexing.parent_rule import build_rule_features
    from src.indexing.parents.norms import Norm

    p_head = "54. Руководитель организации организует ремонт и обслуживание систем."
    p_mid1 = "При монтаже и ремонте соблюдаются проектные решения."
    p_mid2 = "На объекте хранится техническая документация на системы."
    p_tail = "Правообладатель обеспечивает ежегодные испытания сверх срока службы."
    norm = Norm("1479", "item", "54", (p_head, p_mid1, p_mid2, p_tail), 0)

    c119 = {**passage(119, "1479"), "text": p_mid1}
    c120 = {**passage(120, "1479"), "text": p_mid2}
    f119 = build_rule_features(c119["metadata"], p_mid1, norm, norm.text)
    f120 = build_rule_features(c120["metadata"], p_mid2, norm, norm.text)
    assert not f119.missing_list_intro and not f120.missing_list_intro

    path, write = sidecar
    digest = parents.snapshot_hash(path)
    write(
        version=3,
        norms={
            "1479": {
                "1479::item:54:59": {
                    "kind": "item",
                    "number": "54",
                    "text": norm.text,
                }
            }
        },
        entries={
            "1479": {
                "119": {
                    "parent_id": "1479::item:54:59",
                    "text": norm.text,
                    "snapshot_sha256": digest,
                    "rule": f119.model_dump(),
                },
                "120": {
                    "parent_id": "1479::item:54:59",
                    "text": norm.text,
                    "snapshot_sha256": digest,
                    "rule": f120.model_dump(),
                },
            }
        },
    )
    monkeypatch.setattr(v7_config, "PARENT_CONTEXT_MODE", "rule")

    # Single clean child stays child in rule mode.
    single = packed([c119])
    assert single["parent_context"]["replaced"] == 0
    assert single["final_context"][0]["text"] == p_mid1

    # Two distinct children from the same compact parent merge into the full norm.
    merged = packed([c119, c120])
    assert len(merged["final_context"]) == 1
    assert merged["parent_context"]["replaced"] == 1
    assert merged["parent_context"]["deduplicated"] == 1
    assert p_tail in merged["final_context"][0]["text"]
    assert merged["final_context"][0]["metadata"]["child_chunk_ids"] == [119, 120]
