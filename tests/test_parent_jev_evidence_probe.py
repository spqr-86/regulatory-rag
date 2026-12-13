"""Standard Jev state, immutable preparations and explicit conservative retention."""

# ANCHOR: mocked provider replies → no lost forced evidence or partial-case success.
import copy
import json

import httpx
import pytest

from eval import parent_jev_evidence_probe as probe
from eval.jev_client import JevClient, JevSettings


def candidate(text="Правило и исключение.", *, eligible=True):
    return {
        "chunk_id": 1,
        "text": text,
        "metadata": {
            "source": "law.md",
            "document_title": "Правила работы",
            "heading_path": "Правила работы > Пункт 1",
            "parent_complete": True,
            "selector_eligible": eligible,
            "selector_keep_reasons": [] if eligible else ["oversize"],
        },
        "reference": "NEVER SEND GOLD",
        "answer": "NEVER SEND ANSWER",
    }


def test_structural_part_scores_keep_whole_article_and_missing_part_blocks(
    tmp_path, monkeypatch
):
    import hashlib

    from src.indexing.evidence_structure import StructuredNorm, split_structure

    text = (
        "Статья 1. Правило\n1. Основное условие:\n"
        + "а) Существенное условие исполнения.\n" * 230
        + "2. Исключения:\n"
        + "б) Дополнительная оговорка.\n" * 200
        + "За исключением случая в конце статьи."
    )
    unit = candidate(text, eligible=False)
    unit["metadata"]["parent_id"] = "law.md::article:1:0"
    norm = StructuredNorm(
        parent_id="law.md::article:1:0",
        kind="article",
        number="1",
        text=text,
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        parts=split_structure(text, "article"),
    )
    requests, owners = probe.case_requests(
        "G001", "q", [unit], {norm.parent_id: norm}, "typesafe/jev-1.14"
    )
    assert len(requests) == 2 and set(owners.values()) == {1}
    blocked = copy.deepcopy(unit)
    blocked["metadata"]["selector_keep_reasons"].append("unknown_table_headers")
    assert probe.case_requests(
        "G001", "q", [blocked], {norm.parent_id: norm}, "typesafe/jev-1.14"
    ) == ({}, {})
    assert all(
        len(body["state"]["passage"]["text"]) <= 12000 for body in requests.values()
    )
    assert all(
        body["state"]["passage"]["parent_complete"] is False
        for body in requests.values()
    )
    row = {
        "cohort": "fixed8",
        "query": "q",
        "candidates": [unit],
        "requests": requests,
        "request_owners": owners,
    }
    monkeypatch.setattr(probe, "load", lambda _: {"cases": {"G001": row}})
    probabilities = iter((0.9, 0.01))
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "model": "typesafe/jev-1.14",
                    "answers": {
                        "relevant": {"type": "noul", "noul": next(probabilities)}
                    },
                    "usage": {"input_tokens": 100, "cost": 0.0000042},
                },
            )
        )
    ) as http:
        client = JevClient(
            JevSettings(api_key="test"), tmp_path / "jev-calls", http=http
        )
        for i, (key, body) in enumerate(requests.items()):
            client.invoke(probe.JevRequest.model_validate(body), key)
            result = probe.report(tmp_path, threshold=0.35)["cases"][0]
            if i == 0:
                assert result["status"] == "not_scored" and "selected_ids" not in result
        assert result["selected_ids"] == [1] and result["forced_keep_ids"] == []
        assert result["selected_evidence_chars"] == len(text)
        assert row["candidates"][0]["text"].endswith(
            "За исключением случая в конце статьи."
        )


def test_single_passage_in_state_no_labels_and_no_batch_instructions():
    passage = candidate()
    before = copy.deepcopy(passage)
    request = probe.make_request("Как поступить?", passage, "typesafe/jev-1.14")
    assert request.state["query"] == "Как поступить?"
    assert request.state["passage"]["text"] == passage["text"]
    assert request.state["passage"]["document_title"] == "Правила работы"
    assert set(request.questions) == {"relevant"}
    assert isinstance(request.questions["relevant"].instructions, str)
    assert "NEVER SEND" not in json.dumps(request.model_dump())
    assert passage == before
    for query, unit in (
        (" ", passage),
        ("q", candidate(eligible=False)),
        ("q", candidate("x" * 12001)),
    ):
        with pytest.raises(ValueError):
            probe.make_request(query, unit, "typesafe/jev-1.14")


def test_many_short_article_parts_pack_at_boundaries_before_scoring():
    import hashlib

    from src.indexing.evidence_structure import StructuredNorm, split_structure

    text = "Статья 1. Правила\n" + "".join(
        f"{i}. Условие исполнения правила: " + "подробное условие " * 12 + "\n"
        for i in range(1, 70)
    )
    unit = candidate(text, eligible=False)
    unit["metadata"]["parent_id"] = "law.md::article:1:0"
    norm = StructuredNorm(
        parent_id="law.md::article:1:0",
        kind="article",
        number="1",
        text=text,
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        parts=split_structure(text, "article"),
    )
    requests, owners = probe.case_requests(
        "G001", "q", [unit], {norm.parent_id: norm}, "typesafe/jev-1.14"
    )
    assert len(requests) == 2 and set(owners.values()) == {1}
    assert all(len(r["state"]["passage"]["text"]) <= 12000 for r in requests.values())


def test_ledger_replay_selection_keeps_oversize_and_exposes_missing(
    tmp_path, monkeypatch
):
    units = [
        candidate(),
        candidate("Нерелевантная норма."),
        candidate("Большая норма с исключением.", eligible=False),
    ]
    requests = {
        f"G001P{i:04d}": probe.make_request("q", p, "typesafe/jev-1.14").model_dump()
        for i, p in enumerate(units, 1)
        if p["metadata"]["selector_eligible"]
    }
    manifest = {
        "cases": {
            "G001": {
                "cohort": "fixed8",
                "query": "q",
                "candidates": units,
                "requests": requests,
            }
        }
    }
    monkeypatch.setattr(probe, "load", lambda _: manifest)
    responses = iter((0.8, 0.1))
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "model": "typesafe/jev-1.14-20261014",
                "answers": {"relevant": {"type": "noul", "noul": next(responses)}},
                "usage": {"input_tokens": 50, "cost": 0.0000021},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        client = JevClient(
            JevSettings(api_key="test"), tmp_path / "jev-calls", http=http
        )
        key, body = next(iter(requests.items()))
        client.invoke(probe.JevRequest.model_validate(body), key)
        incomplete = probe.report(tmp_path, threshold=0.35)
        assert incomplete["cases"][0]["status"] == "not_scored"
        assert "selected_ids" not in incomplete["cases"][0]
        for key, body in requests.items():
            client.invoke(probe.JevRequest.model_validate(body), key)
        report = probe.report(tmp_path, threshold=0.35)
        row = report["cases"][0]
        assert row["selected_ids"] == [1, 3] and row["forced_keep_ids"] == [3]
        assert report["summary"]["provider_cost_usd"] == pytest.approx(0.0000042)
        assert len(seen) == 2
    with pytest.raises(ValueError, match="case id"):
        client.invoke(probe.JevRequest.model_validate(body), "G001/../../escape")
    # A journal for other state must never supply a valid-looking score.
    record_path = tmp_path / "jev-calls/G001P0001.json"
    record = json.loads(record_path.read_text())
    record["request_sha256"] = "wrong"
    record_path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="different request"):
        probe.report(tmp_path, threshold=0.35)


def test_generation_guard_refuses_whole_context_instead_of_clipping():
    units = [candidate("Условие. " * 3000), candidate("Исключение в самом конце.")]
    with pytest.raises(ValueError, match="budget"):
        probe.checked_context(units, token_budget=100)
    result = probe.checked_context(units, token_budget=60000)
    assert len(result) == 2 and result[-1]["text"] == units[-1]["text"]


def test_reference_context_blocks_missing_links_and_growth_without_losing_tail():
    from src.indexing.parent_context import ParentSidecar, StoredNorm
    from src.indexing.parent_evidence import DocumentTitle

    owner = candidate("1. Согласно пункту 2 настоящих Правил.")
    owner["metadata"].update(
        source="law.md", parent_id="law.md::item:1:0", parent_complete=True
    )
    sidecar = ParentSidecar(
        version=3,
        snapshot_sha256="snapshot",
        entries={},
        source_sha256={"law.md": "hash"},
        norms={
            "law.md": {
                "law.md::item:1:0": StoredNorm(
                    kind="item", number="1", text=owner["text"]
                )
            }
        },
    )
    titles = {"law.md": DocumentTitle(title="Правила", source_sha256="hash")}
    result = probe.reference_context([owner], sidecar, titles)
    assert result["status"] == "unresolved_references"
    large = "2. " + "Условие. " * 30000 + "Исключение в самом конце."
    sidecar = sidecar.model_copy(
        update={
            "norms": {
                "law.md": {
                    **sidecar.norms["law.md"],
                    "law.md::item:2:1": StoredNorm(kind="item", number="2", text=large),
                }
            }
        }
    )
    result = probe.reference_context([owner], sidecar, titles)
    assert result["references_complete"] and result["status"] == "over_budget"
    assert result["passages"][-1]["text"].endswith("Исключение в самом конце.")


def test_reference_closure_does_not_turn_empty_selection_into_ready_context():
    from src.indexing.parent_context import ParentSidecar

    sidecar = ParentSidecar(version=3, snapshot_sha256="snapshot", entries={})
    result = probe.reference_context([], sidecar, {})
    assert result["status"] == "empty" and result["passages"] == []


def test_reference_report_replays_paid_scores_without_overwriting_old_report(
    tmp_path, monkeypatch
):
    from src.indexing.parent_context import ParentSidecar, StoredNorm
    from src.indexing.parent_evidence import DocumentTitle

    rule, exception = candidate(
        "62. За исключением пункта 7 настоящих Правил."
    ), candidate("7. При переводе повторное обучение не требуется.")
    for p, number, ordinal in [(rule, "62", 1), (exception, "7", 0)]:
        p["metadata"].update(
            parent_id=f"law.md::item:{number}:{ordinal}", parent_complete=True
        )
    sidecar = ParentSidecar(
        version=3,
        snapshot_sha256="snapshot",
        entries={},
        source_sha256={"law.md": "hash"},
        norms={
            "law.md": {
                p["metadata"]["parent_id"]: StoredNorm(
                    kind="item", number=number, text=p["text"]
                )
                for p, number in [(rule, "62"), (exception, "7")]
            }
        },
    )
    sidecar_path, title_path = tmp_path / "sidecar.json", tmp_path / "titles.json"
    sidecar_path.write_text(sidecar.model_dump_json())
    title_path.write_text(
        json.dumps(
            {
                "law.md": DocumentTitle(
                    title="Правила", source_sha256="hash"
                ).model_dump()
            }
        )
    )
    bodies = {
        f"G001P{i:04d}": probe.make_request("q", p, "typesafe/jev-1.14").model_dump()
        for i, p in enumerate([rule, exception], 1)
    }
    manifest = {
        "identity": {
            "files": {
                "sidecar": {"path": str(sidecar_path)},
                "titles": {"path": str(title_path)},
            }
        },
        "cases": {
            "G001": {
                "cohort": "fixed8",
                "candidates": [rule, exception],
                "requests": bodies,
            }
        },
    }
    monkeypatch.setattr(probe, "load", lambda _: manifest)
    scores = iter((0.9, 0.1))
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "model": "typesafe/jev-1.14",
                    "answers": {"relevant": {"type": "noul", "noul": next(scores)}},
                    "usage": {"input_tokens": 100, "cost": 0.0000042},
                },
            )
        )
    ) as http:
        client = JevClient(
            JevSettings(api_key="test"), tmp_path / "jev-calls", http=http
        )
        for key, body in bodies.items():
            client.invoke(probe.JevRequest.model_validate(body), key)
    plain = probe.report(tmp_path, threshold=0.35)
    previous = (tmp_path / "report-0.35.json").read_bytes()
    linked = probe.report(tmp_path, threshold=0.35, keep_references=True)
    assert (tmp_path / "report-0.35.json").read_bytes() == previous
    assert (tmp_path / "report-0.35-references.json").is_file()
    assert (
        plain["cases"][0]["selected_ids"] == linked["cases"][0]["selected_ids"] == [1]
    )
    assert linked["summary"]["paired_reference_contexts_ready"] == 1
    assert (
        linked["cases"][0]["reference_contexts"]["jev"]["passages"][-1]["text"]
        == exception["text"]
    )
    assert linked["cases"][0]["reference_contexts"]["all"]["added_parent_ids"] == []


def test_prepare_binds_inputs_rejects_payload_tampering_and_preserves_case_cohorts(
    tmp_path,
):
    from scripts.build_parent_sidecar import build_entry
    from src.indexing.parent_context import ParentSidecar, StoredNorm
    from src.indexing.parents.norms import Norm

    norm = Norm(
        "law.md",
        "article",
        "1",
        ("Статья 1. Правила работы", "1. Условие и исключение."),
        0,
    )
    passage = {
        "chunk_id": 1,
        "text": norm.text,
        "metadata": {"source": "law.md", "heading_path": "Статья 1. Правила работы"},
    }
    entry = build_entry(
        {**passage["metadata"], "chroma:document": passage["text"]},
        [norm],
        norm,
        "snapshot",
    )
    sidecar = ParentSidecar(
        version=3,
        snapshot_sha256="snapshot",
        source_sha256={"law.md": "source"},
        entries={"law.md": {"1": entry}},
        norms={
            "law.md": {
                norm.id: StoredNorm(kind=norm.kind, number=norm.number, text=norm.text)
            }
        },
    )
    sidecar_path, frozen_path, title_path = [
        tmp_path / f"{name}.json" for name in ("sidecar", "frozen", "titles")
    ]
    sidecar_path.write_text(sidecar.model_dump_json())
    frozen_path.write_text(
        json.dumps(
            {
                "snapshot": "/unused-snapshot",
                "snapshot_sha256": "snapshot",
                "cases": [
                    {
                        "case_id": "G002",
                        "inputs": {"question": "q"},
                        "passages": [passage],
                        "reference": "SECRET GOLD",
                    }
                ],
            }
        )
    )
    title_path.write_text(
        json.dumps({"law.md": {"title": "Правила работы", "source_sha256": "source"}})
    )
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "manifest.json").write_text(json.dumps({"index_path": "/unused-snapshot"}))
    (fresh / "outputs.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "case_id": case,
                    "inputs": {"question": "fresh question"},
                    "outputs": {
                        "answer": "SECRET ANSWER",
                        "retrieval_attempts": [{"passages": [passage]}],
                    },
                }
            )
            for case in ("G003", "G002", "G001")
        )
    )
    out = tmp_path / "prepared"
    manifest = probe.prepare(
        out,
        frozen_path=frozen_path,
        sidecar_path=sidecar_path,
        titles_path=title_path,
        fresh_source=fresh,
        fresh_count=1,
    )
    assert list(manifest["cases"]) == ["G002", "G001"]
    assert manifest["cases"]["G001"]["cohort"] == "fresh_for_jev"
    assert probe.load(out) == manifest
    assert "SECRET" not in json.dumps(manifest)
    damaged = copy.deepcopy(manifest)
    damaged["cases"]["G001"]["requests"]["G001P0001"]["state"]["query"] = "tampered"
    (out / "manifest.json").write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="requests/evidence"):
        probe.load(out)
    (out / "manifest.json").write_text(json.dumps(manifest))
    title_path.write_text("{}")
    with pytest.raises(ValueError, match="inputs changed"):
        probe.load(out)
