"""Offline boundary and context-isolation checks for Jev selection."""

# ANCHOR: documented API response + recorded corpus passages → strict selection,
# budget-before-send, replay without API calls, and identical parent/pack policies.
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from eval import parent_jev_probe as probe
from eval.jev_client import JevClient, JevError, JevRequest, JevResponse, JevSettings
from eval.parent_jev_probe import build_context, make_request, selected_ids
from src.indexing.parent_context import ParentSidecar


@pytest.fixture
def documented():
    path = Path(__file__).parent / "fixtures/jev_noul_documented.json"
    return json.loads(path.read_text())["response"]


def test_documented_response_and_invalid_probabilities(documented):
    assert (
        JevResponse.model_validate(documented).answers["is_repeat_contact"].noul == 0.93
    )
    for bad in ("0.5", True, -0.01, 1.01, float("nan")):
        value = copy.deepcopy(documented)
        value["answers"]["is_repeat_contact"]["noul"] = bad
        with pytest.raises(ValidationError):
            JevResponse.model_validate(value)


def test_selection_requires_complete_matching_ids_and_keeps_uncertain(documented):
    response = JevResponse.model_validate(documented)
    with pytest.raises(ValueError, match="question"):
        selected_ids(response, 2, threshold=0.35)
    # Deliberately mutated contract example; not a claim about model quality.
    value = copy.deepcopy(documented)
    value["answers"] = {
        "fragment_1": {"type": "noul", "noul": 0.35},
        "fragment_2": {"type": "noul", "noul": 0.05},
    }
    response = JevResponse.model_validate(value)
    assert selected_ids(response, 2, threshold=0.35) == [1]
    assert selected_ids(response, 2, threshold=0.9) == []
    for bad in (-1, 2, float("nan")):
        with pytest.raises(ValueError):
            selected_ids(response, 2, threshold=bad)


def test_request_exposes_query_and_only_its_own_passage_per_question():
    passages = [
        {"text": "alpha", "chunk_id": 5, "metadata": {"source": "a.md"}},
        {"text": "beta", "chunk_id": 5, "metadata": {"source": "b.md"}},
    ]
    before = copy.deepcopy(passages)
    request = make_request("question", passages, "jev-1.14.0")
    assert request.state == {"query": "question"}
    assert set(request.questions) == {"fragment_1", "fragment_2"}
    assert "alpha" in json.dumps(request.questions["fragment_1"].model_dump())
    assert "beta" not in json.dumps(request.questions["fragment_1"].model_dump())
    assert passages == before


def request_for_documented():
    return JevRequest.model_validate(
        {
            "model": "jev-1.13.0",
            "state": {"query": "test"},
            "questions": {
                key: {"type": "noul", "instructions": "Test contract only"}
                for key in ("is_human_escalation", "is_repeat_contact")
            },
        }
    )


def test_openrouter_endpoint_dated_model_and_billed_cost(tmp_path):
    raw = json.loads(
        (Path(__file__).parent / "fixtures/jev_openrouter_documented.json").read_text()
    )["response"]
    request = JevRequest(
        model="typesafe/jev-1.14",
        state={"query": "test"},
        questions={
            "refund": {"type": "noul", "instructions": "Is a refund requested?"}
        },
    )
    seen = []

    def handle(http_request):
        seen.append(http_request)
        assert str(http_request.url) == "https://openrouter.ai/api/alpha/decisions"
        return httpx.Response(200, json=raw)

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        client = JevClient(JevSettings(api_key="test"), tmp_path, http=http)
        response = client.invoke(request, "G001")
        assert response.model == "typesafe/jev-1.14-20261014"
        client.invoke(request, "G001")
        assert len(seen) == 1
        assert client.accounted_cost() == pytest.approx(0.000012054)
    record = json.loads((tmp_path / "G001.json").read_text())
    assert record["provider_cost_usd"] == pytest.approx(raw["usage"]["cost"])
    assert record["raw_response"]["id"] == raw["id"]
    with pytest.raises(JevError, match="model"):
        JevClient._validate({**raw, "model": "typesafe/jev-1.15-20261021"}, request)


def test_openrouter_missing_cost_keeps_reservation_even_with_tokens(tmp_path):
    request = JevRequest(
        model="typesafe/jev-1.14",
        state={"query": "test"},
        questions={
            "refund": {"type": "noul", "instructions": "Is a refund requested?"}
        },
    )
    raw = {
        "model": "typesafe/jev-1.14-20261014",
        "answers": {"refund": {"type": "noul", "noul": 0.5}},
        "usage": {"input_tokens": 100, "output_tokens": 1},
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=raw))
    ) as http:
        client = JevClient(JevSettings(api_key="test"), tmp_path, http=http)
        client.invoke(request, "G001")
        assert client.accounted_cost() == client.settings.reserve_usd
    assert json.loads((tmp_path / "G001.json").read_text())["cost_unknown"]


def test_client_records_usage_replays_and_rejects_changed_request(tmp_path, documented):
    seen = []

    def handle(request):
        seen.append(request)
        assert request.url == "https://api.typesafe.ai/v1/systemone"
        assert request.headers["Authorization"] == "Bearer test-secret"
        return httpx.Response(
            200, json=documented, headers={"x-request-id": "req-test"}
        )

    settings = JevSettings(api_key="test-secret")
    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        client = JevClient(settings, tmp_path, http=http)
        response = client.invoke(request_for_documented(), "G001")
        assert response.model == "jev-1.13.0"
        client.invoke(request_for_documented(), "G001")
        assert len(seen) == 1
        changed = request_for_documented().model_copy(
            update={"state": {"query": "other"}}
        )
        with pytest.raises(JevError, match="different request"):
            client.invoke(changed, "G001")
    record = (tmp_path / "G001.json").read_text()
    assert "test-secret" not in record
    assert json.loads(record)["rate_card_cost_usd"] == pytest.approx(360 * 0.042 / 1e6)
    assert json.loads(record)["provider_cost_usd"] is None


def test_budget_refuses_before_network_and_unknown_reserves(tmp_path, documented):
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(200, json={**documented, "usage": {}})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        client = JevClient(
            JevSettings(api_key="test", ceiling_usd=0.005, reserve_usd=0.003),
            tmp_path,
            http=http,
        )
        client.invoke(request_for_documented(), "G001")
        with pytest.raises(JevError, match="ceiling"):
            client.invoke(request_for_documented(), "G002")
    assert len(seen) == 1
    assert json.loads((tmp_path / "G001.json").read_text())["cost_unknown"]


@pytest.mark.parametrize("status", [401, 422, 429, 503])
def test_http_errors_are_not_silent_or_automatically_retried(tmp_path, status):
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(status, text="Do not log upstream body or secrets")

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        client = JevClient(JevSettings(api_key="test"), tmp_path, http=http)
        with pytest.raises(JevError, match=str(status)):
            client.invoke(request_for_documented(), "G001")
        with pytest.raises(JevError, match="Unresolved"):
            client.invoke(request_for_documented(), "G001")
    assert len(seen) == 1


def test_invalid_reply_saved_and_reserved_without_repeating(tmp_path):
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"answers": {}})
        )
    ) as http:
        client = JevClient(JevSettings(api_key="test"), tmp_path, http=http)
        with pytest.raises(JevError, match="Invalid"):
            client.invoke(request_for_documented(), "G001")
    record = json.loads((tmp_path / "G001.json").read_text())
    assert record["cost_unknown"] and "raw_response" in record


def test_context_expands_selected_only_and_preserves_missing_parent():
    sidecar = ParentSidecar(version=2, snapshot_sha256="x", entries={})
    passages = [
        {"text": "keep", "chunk_id": 1, "metadata": {"source": "a"}},
        {"text": "drop", "chunk_id": 2, "metadata": {"source": "a"}},
    ]
    before = copy.deepcopy(passages)
    assert build_context(passages, [1], sidecar).passages == [passages[0]]
    assert build_context(passages, [], sidecar).passages == []
    assert passages == before
    for ids in ([0], [3], [1, 1]):
        with pytest.raises(ValueError):
            build_context(passages, ids, sidecar)


def test_recorded_fixed8_context_uses_identical_parent_policy():
    root = Path(__file__).parents[1] / "eval/runs/parent_all_vs_react_fixed8_2026-10-21"
    if not (root / "frozen.json").exists():
        pytest.skip("local fixed retrieval artifacts absent")
    sidecar = ParentSidecar.model_validate_json((root / "sidecar.json").read_bytes())
    rows = json.loads((root / "frozen.json").read_text())["cases"]
    for row in rows:
        passages = row["passages"]
        all_context = build_context(
            passages, list(range(1, len(passages) + 1)), sidecar
        )
        selected = build_context(passages, [1], sidecar)
        allowed = {
            (p.get("metadata", {}).get("source"), p["text"])
            for p in all_context.passages
        }
        # Packing can drop late parents in All, so subset checks require no clipping.
        if all_context.dropped == 0:
            assert all(
                (p.get("metadata", {}).get("source"), p["text"]) in allowed
                for p in selected.passages
            )
        assert len(selected.passages) <= len(all_context.passages)


def test_report_and_matched_generation_without_selector_history(tmp_path, monkeypatch):
    # Orchestration test; scores are explicit test inputs, not model-quality evidence.
    passages = [
        {"text": "first", "chunk_id": 1, "metadata": {"source": "a"}},
        {"text": "second", "chunk_id": 2, "metadata": {"source": "a"}},
    ]
    rows = [
        {
            "case_id": case,
            "inputs": {"question": "query"},
            "passages": passages,
            "reference": {"relevant_chunk_ids": ["a#1", "a#2"]},
        }
        for case in ("G001", "G002")
    ]
    frozen = {"cases": rows, "prompt": "Q __QUESTION__\nN __COUNT__\n__CONTEXT__"}
    request = make_request("query", passages, "jev-1.14.0")
    manifest = {"requests": {row["case_id"]: request.model_dump() for row in rows}}
    sidecar = ParentSidecar(version=2, snapshot_sha256="x", entries={})
    monkeypatch.setattr(probe, "load", lambda out: (manifest, frozen, sidecar))
    raw = {
        "model": "jev-1.14.0",
        "answers": {
            "fragment_1": {"type": "noul", "noul": 0.9},
            "fragment_2": {"type": "noul", "noul": 0.01},
        },
        "usage": {"input_tokens": 500, "output_tokens": 10},
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=raw))
    ) as http:
        client = JevClient(
            JevSettings(api_key="test"), tmp_path / "jev-calls", http=http
        )
        client.invoke(request, "G001")
    report = probe.report(tmp_path, threshold=0.35)
    assert report[0]["selected_ids"] == [1]
    assert report[0]["labelled_raw_hits_dropped"] == ["a#2"]
    assert report[1]["status"] == "not_scored"
    assert report[0]["selected_prompt_chars"] < report[0]["all_prompt_chars"]
    empty = probe.report(tmp_path, threshold=0.99)
    assert empty[0]["status"] == "empty_selection"
    summary = json.loads((tmp_path / "report-0.99.json").read_text())["summary"]
    assert summary["scored_cases"] == 1 and summary["comparable_nonempty_cases"] == 0
    assert summary["selected_prompt_chars_on_nonempty"] == 0
    sent = []

    def invoke(messages):
        sent.append(messages)
        return SimpleNamespace(
            content="contract answer",
            usage_metadata={},
            response_metadata={"token_usage": {"cost": 0.001}, "finish_reason": "stop"},
        )

    monkeypatch.setattr(
        probe,
        "model_for",
        lambda: SimpleNamespace(
            invoke=invoke,
            model_name="contract-test-model",
            temperature=0.0,
            extra_body={},
        ),
    )
    # Full-batch validation prevents spending on G001 before discovering missing G002.
    with pytest.raises(ValueError, match="not_scored"):
        probe.generate(tmp_path, cases=None, threshold=0.35, ceiling=0.1, reserve=0.01)
    assert not sent
    probe.generate(tmp_path, cases=["G001"], threshold=0.35, ceiling=0.1, reserve=0.01)
    assert len(sent) == 2 and all(len(messages) == 1 for messages in sent)
    assert "second" in sent[0][0].content and "second" not in sent[1][0].content
    assert all(
        policy not in messages[0].content
        for messages in sent
        for policy in ("Could this passage", "Черновик")
    )
    probe.generate(tmp_path, cases=["G001"], threshold=0.35, ceiling=0.1, reserve=0.01)
    assert len(sent) == 2  # Re-running does not repeat paid calls.
    summary = json.loads((tmp_path / "report-0.35.json").read_text())["summary"]
    assert summary["paired_answer_cases"] == 1
    assert summary["generation_provider_cost_usd"] == {"all": 0.001, "jev": 0.001}


def test_expanded_mode_can_score_30_candidates_without_changing_raw_limit():
    passages = [
        {"text": f"legal passage {i}", "chunk_id": i, "metadata": {"source": "a"}}
        for i in range(30)
    ]
    request = make_request("question", passages, "typesafe/jev-1.14", stage="expanded")
    assert len(request.questions) == 30
    with pytest.raises(ValueError):
        make_request("question", passages, "typesafe/jev-1.14")
    with pytest.raises(ValueError):
        make_request(
            "question", passages + [passages[0]], "typesafe/jev-1.14", stage="expanded"
        )
    assert "reading its parent" not in json.dumps(request.model_dump())


def test_expanded_mode_reads_all_first_then_filters_without_reexpanding(tmp_path):
    root = Path(__file__).parents[1] / "eval/runs/parent_all_vs_react_fixed8_2026-10-21"
    if not (root / "frozen.json").exists():
        pytest.skip("local fixed retrieval artifacts absent")
    sidecar = ParentSidecar.model_validate_json((root / "sidecar.json").read_bytes())
    row = next(
        r
        for r in json.loads((root / "frozen.json").read_text())["cases"]
        if r["case_id"] == "G079"
    )
    candidates = probe.selector_candidates(row, sidecar, stage="expanded")
    before = copy.deepcopy(candidates)
    index = next(
        i
        for i, p in enumerate(candidates, 1)
        if p["metadata"].get("parent_id") == "426-ФЗ.pdf::article:9:9"
    )
    request = make_request(
        row["inputs"]["question"], candidates, "typesafe/jev-1.14", stage="expanded"
    )
    question = request.questions[f"fragment_{index}"].model_dump()
    assert "Комиссию возглавляет работодатель" in json.dumps(
        question, ensure_ascii=False
    )
    assert question["instructions"]["passage"]["heading"] == "426-ФЗ.pdf::article:9:9"
    kept = probe.selected_context(row, [index], sidecar, stage="expanded")
    assert kept.passages == [candidates[index - 1]]
    assert candidates == before
    all_context = build_context(
        row["passages"], list(range(1, len(row["passages"]) + 1)), sidecar
    )
    assert candidates == all_context.passages
    probe.prepare(tmp_path, stage="expanded")
    manifest, _, _ = probe.load(tmp_path)
    assert manifest["identity"]["selector_stage"] == "expanded"
    assert len(manifest["requests"]["G020"]["questions"]) == 28


def test_previous_raw_manifest_still_loads():
    root = (
        Path(__file__).parents[1] / "eval/runs/parent_jev_openrouter_probe_2026-10-21"
    )
    if not (root / "manifest.json").exists():
        pytest.skip("local previous raw pilot absent")
    manifest, _, _ = probe.load(root)
    assert manifest["identity"].get("selector_stage", "raw") == "raw"
